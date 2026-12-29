# Which part of the learned graph was wrong?

## Mechanism

See [mixed.md](mixed.md) for task generation. In those 48 mixed tasks the
original system inferred 32 correct graphs. Pinning every graph to the
simulator's true graph increased mean squared error from .063470 to
.159839. Substituting the exact functions, then letting the program search
again, gave .000947 and 48/48 exact trees. Substituting the functions
while preserving the chosen graph gave .074893. These four diagnostics in
diagnosis.json are privileged. None is a learner score.

The task readout is a slope and an intercept. Minimizing over these
parameters makes training unable to distinguish a feature z from its
negative on a two-leaf task. Three-leaf practice can in principle resolve
this. However the conditional instruction is sometimes almost odd in its
first input. With an axis-aligned gate, equal branch slopes on x, and
opposite slopes of equal magnitude on y, g(-x,y) = -g(x,y) away from
zero. Then h = -g gives h(h(x,y),z) = g(g(x,y),z). Actual coefficients
are only approximately symmetric. In a new mixed graph f(g(x,y),w),
a different function f can respond quite differently to that sign.
A final affine fit usually cannot undo the damage.

On diagnostic inputs, the four failed histories had conditional-output
correlations below -.98 with the generating function. The eight remaining
histories had positive correlations. All 16 initial errors were in the
former group. Parameter error alone or a graph score alone hides this.

## Change

In swm/src/swm2/v3gpu, conventions.py represents several executable views
of a two-operation memory. episode.research_episode dispatches these to
combine.run. Its compilation step evaluates candidate features on observed
inputs and unlabeled offers. For each of 25 prefixes it fits an affine
readout with a slope penalty .03, selecting the minimum penalized error
jointly over graphs and orientations. The trace contains the chosen
proposal, competing mean prediction and disagreement before buying. The
artifact stores the actual signed operations and tree. episode.deploy
fits a new slope and intercept from the paid rows. Inner operations are
reused. This is not a fresh training of every weight or a learned search
algorithm. No label for a test query enters selection.

The original considers 2,200 candidates per prefix. Joint sign selection
considers 8,800, some functionally equivalent. Across the full episode
that is 55,000 versus 220,000 candidate fits, excluding deployment.
Testing each fixed pair of signs separately totals 220,000 fits. Matching
the number of fits does not imply equal wall time. The primary comparison
uses the original buyer's support. Its costs belong to both arms if the
joint policy depends on those purchases. The active arm buys for itself.

## Development

Re-running the same problems reproduced all 48 baseline curves at all
five budgets. Joint selection reached .008029 and 48/48 correct trees.
Removing the signs after selection increased loss by .15181 on average.
The entire initial benefit came from four histories. This is a targeted
repair, with its hypothesis formed using these very problems.

## Locked result on new training histories

The [plan](orientation_plan.md) and code were committed at 6829b10 before
testing 12 independent new histories drawn from the same simulator. There
were four recipients per condition per history. Each has 96 query rows.
At the same purchased 32 rows:

| Problem | Original | Joint orientations | Repeated practice |
| --- | ---: | ---: | ---: |
| First operation only | .001074 | .001074 | .001074 |
| Conditional operation only | .024983 | .026633 | .025640 |
| Mixed | .023252 | .009080 | .011120 |

The primary reduction was .014172 [0,.042514]. **The preregistered
criterion failed.** Just one training history accounted for more than
99% of the gain. Original trees correct on 44/48 mixed problems, joint
48/48. Mean harm in the other two conditions stayed within .01 at 32.
At eight it exceeded .01 for both, an early cost of extra alternatives.
The conditional-only task also got slightly worse at 32. The best fixed
sign across all recipients of each kind in hindsight scored .001074,
.022623 and .023252, respectively.

On mixed tasks, joint MSE at 8/12/16/24/32 was .076919, .027041,
.009468, .009134, .009080. The fraction under .05 went from 41/48 at
eight to 46/48 at sixteen and stayed there. On an independent active
purchase path it finished at .009319, passive .009307. There is no
evidence here for a final advantage from active selection.

Freezing the whole program at eight and refitting only its output cost
.035806 [.004956,.075957] at 32. Freezing only the signs while continuing
to revise the graph cost .006038 [-.000049,.016790]. Using another
problem's outcomes for rows 9 through 32 during selection and true rows
for final fitting cost .476660 [.423883,.539374]. Restoration exactly
reproduced the losses. The evidence supports graph revision. It does not
isolate a benefit from revising signs after eight. Compared with training
on repeated tasks at the same update count, the benefit of extra distinct
practice was .002040 [-.008639,.011395] at 32 and its growth from eight
was -.034133 [-.118148,.032716]. No reliable advantage from more
distinct practice. The rows for fitting the original buyer are common
to both arms. The intervals use the 12 histories as units.

## Challenge using a cheap rule

The simulator has a shortcut. Conditional functions here have increasing
outputs on the x axis within each branch. blind_sign.py probes each
learned second instruction at 64 synthetic points with its other input
zero and reverses its sign for negative slope. This supplies a bias about
the generator. It requires no recipient feedback to choose signs, though
graph selection still uses support. It found all four negative orientations
in development and the one in the new set. On all 48 new mixed tasks,
replaying its single selection using fixed_by_sign scores yields .044400
at 8, .009053 at 32. This matches joint inference at 32 for one quarter
the candidate fits given the same rows. The control is post hoc.

Could experience teach the convention? prior_replay.py takes the sign
chosen on support from one earlier mixed task and reuses it on three other
mixed tasks per history. Only the sign transfers. On these 36 recipients,
mean 32-row loss was .009339 versus .025209 originally and .009376 for
per-recipient joint inference. The first mixed task had already cost
32 labels and four-view search. Its sign exactly matched the hand rule
on all twelve histories. Using its first eight instead gave .017252,
using a purely conditional task .027157 and an unrelated history .043027.
These are cached selection counterfactuals with a common buying policy.
The one-task advantage over the original also has a zero lower bound.
This is not evidence of an autonomous discovery procedure.

## Residual diagnosis

For the two histories containing the largest residual mixed errors
(871000 and 876000), all eight chosen trees matched truth. localize.py
checks the same rows at the known tree, intervening on one learned
operation at a time. Squared error within .1 of the true conditional
boundary accounted for 94.1% in each history, on 55/384 and 39/384
questions respectively. With the exact conditional operation, mean MSE
fell from .02630 and .05204 to .00099 and .00120. With only the exact
smooth operation it stayed at .02635 and .05192. These are privileged
diagnostics deliberately selected after seeing the errors.

 
## Re-fitting from practice

The follow-up in consolidation_study.py re-infers graph assignments on
every optimizer step and revisits all practice rows. It compares 100
full-batch updates at the same gate width with 100 updates progressively
sharpening the gate. No new labels. Purchases are fixed from the original
investigator. Search at each scored prefix is recomputed directly because
the final choice depends only on the rows then available. Both selected
histories stayed in development.

| 32 observations | Initial | Fixed width | Increasing sharpness |
| --- | ---: | ---: | ---: |
| 871000 conditional chain | .01622 | .00242 | .00395 |
| 876000 conditional chain | .05122 | .01151 | .00745 |
| 871000 mixed | .02630 | .01085 | .01783 |
| 876000 mixed | .05204 | .04800 | .05291 |

Both histories improved on homogeneous chains, but on 876000 the repeated
four-task baseline already scored .00650 on mixed trees, far ahead of any
sixteen-task variant. A sharper gate can amplify a misplaced boundary.
Don't promote this update. A useful future intervention would distinguish
poor localization from having too few observations near the transition,
by varying which evidence the investigator obtains during practice.

## Reproduction and expense

Run the setup in [reuse.md](reuse.md) first. Use an empty output directory
or fresh prefixes. The scripts below assume the repo root. The files
under evidence are the archived results. The 12-line confirm_sign.jsonl
is split after line six into confirm_sign_0.jsonl and confirm_sign_1.jsonl.
The audit reads those archived parts directly. The original CPU programs
were launched with one thread for OMP, MKL and OpenBLAS.

```sh
python evidence/test_assembly.py -v
python evidence/test_plastic.py -v
python evidence/diagnose_assembly.py
python evidence/convention_study.py signs
python evidence/convention_study.py confirm_sign --fresh --blocks 12 --seed 867000 --n 4 --blind 0
python evidence/blind_sign.py 867000 > canonical.json
python evidence/blind_sign.py 815000 > canonical_dev.json
python evidence/prior_replay.py --canonical canonical.json confirm_sign.jsonl > prior_replay.json
python evidence/audit_orientation.py
python evidence/localize.py > locus.json
python evidence/consolidation_study.py 867000 4 4 9 > boundary_dev.jsonl
```

Process CPU seconds across methods including discarded candidates,
controls and repeated trainings were 74.95 for diagnosis, 72.30 for the
first repair, 242.75 for the new panel (96.22 in training), 63.95 for the
two shortcut reconstructions, 15.04 for error localization and 41.50 for
the two re-fitting runs. These are incremental measured costs. Imports,
analysis, tests, and a failed initial sign search that emitted no rows
are excluded. No all-in computation advantage has been demonstrated.
The four-view selection is an engineered inductive bias. There is no
trained blind investigator or descendant comparison in this panel.
