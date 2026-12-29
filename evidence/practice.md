# Can choosing measurements during practice improve later learning?

The [protocol](practice_plan.md) was committed at c1eb5bb before the
12-history panel. The separate CPU evidence branch uses its existing
investigator, operation learner and deployment path. No change to a Claude
worker, a frozen campaign or its inputs. No private packets, external
teachers, humans or paid services. These results concern one simulation.

## Why test this?

In two selected difficult histories in [conventions](conventions.md),
over 94% of residual squared error lay near a conditional boundary. A
small error in the position of a jump matters far more than a comparable
error in a smooth coefficient. Full-batch refinement and sharpening failed
to fix one of the two cases. The next question was whether better sampling
during practice could fix the underlying instruction, before a recipient
appears. Simply giving the model the true point of discontinuity would
bypass this question.

## What runs

The experimenter supplies the grouping and a grammar. The code first
learns its existing pair of smooth and conditional operations on separate
blocks of 16 noisy regression tasks and four selection tasks per block,
32 examples per task. Each training history uses new coefficients. Only
oblique conditional tasks are used here. A fresh instance of the same
generator supplies four short practice tasks with a hidden ordered pair
of relevant inputs out of four, unknown gains, offsets and noise. The
learner is told these tasks exercise the second operation. It sees no
true graph, gate or relevant columns.

In swm/src/swm2/v3gpu/probe.py, write the learned instruction as

    z(x) = branch_1(x) if h · [1,x] > 0 else branch_2(x)

The two branches are learned nonlinear maps. Normalize h's direction,
then draw 2,048 hypotheses about angle and offset. For each practice task:

1. Infer the two inputs on the initial 16 measured rows. Keep this local
   binding fixed for the eight paid measurements. For every hypothesis
   fit a regularized slope and intercept for this task.
2. Subtract sum(log(1 + residual^2 / .012)) from the log weight at entry
   to this task, using only the currently measured rows. Recompute from
   the task's starting weights after each purchase to avoid double counting.
   This robust score is a heuristic, not a calibrated probability model.
3. Take 64 systematic samples from these weights, predict each of 1024
   offers, log competing forecasts before buying, and request the unused
   offer with the greatest forecast variance. Update on the actual reply.
4. Carry the final weights across tasks. Export an executable conditional
   operation using the mean gate with a sharper transition. Refit the six
   branch parameters for 64 gradient steps on the original practice tasks,
   holding the new gate fixed. The fit reconsiders latent task wiring at
   every step. This last step is the calibration ablation.

The same research_episode dispatches practice and recipient inference.
On new recipients the updated instruction and its partner are reused to
build the executable graph. The solver searches the earlier sign and tree
grammar, then deploy fits the slope and intercept from scratch. Input rows
are shared random prefixes of length 8, 16 and 32. Each exposes only its
own labels. Scoring uses a separate 96 queries. Goal-directed purchases
happen during practice only. Recipient queries cannot influence teaching.

## What distinguishes the controls

* cal_random uses 8 random rows per task after the same 16. The offers
  are independently sampled so row order is already random.
* cal_open ranks by initial disagreement within each new task, with no
  change to the purchase ranking from that task's eight replies.
* cal_nearest always selects points closest to the original learned
  boundary in the estimated input coordinates.
* cal_replay reuses 24 rows from each of four earlier tasks. It has the
  same number of measurements processed and fits, but no new data and
  a much smaller offer pool.
* cal_cross applies replies from other problems to exactly the adaptive
  purchase indices. Restore asserts equality of the exported parameters
  before calibration. The controls have identical starts, memory, update
  counts and a deterministic calibration procedure.
* initial and cal_initial reuse the starting conditional operation without
  further acquisitions. adaptive and after_one omit branch calibration.
  kernel uses support-only conventional kernel regression with no prior
  practice. It cannot establish a matched-cost comparison.

The instrument is highly structured. Hidden tasks share a gate, a
two-input interface and a family of branch functions. The role estimator,
posterior approximation, buyer formula, calibration procedure and tree
grammar are engineered. The functions, bindings, selected interventions
and fitted graph depend on experience. No inference to self-improvement
of the research procedure follows from a positive outcome here.

## Decision

The primary comparison passed. **Choosing evidence from disagreement helped
on mixed trees. The benefit of revising a batch after each measurement is
unresolved.** Keep the batch buyer as the simpler reference. These are
means on a fixed number of new observations after practice.

| Mixed tree method | 8 | 16 | 32 | Within .01 at 32 |
| --- | ---: | ---: | ---: | ---: |
| Original prior | .056341 | .005917 | .005642 | 28/36 |
| Calibrated prior only | .046654 | .005531 | .005015 | 30/36 |
| Replay | .074227 | .017765 | .005314 | 29/36 |
| Random | .046301 | .005017 | .004753 | 31/36 |
| Nearest | .041779 | .003603 | .003181 | 32/36 |
| Batch disagreement | .040727 | .002517 | .002139 | 35/36 |
| Sequential disagreement | .040699 | .002507 | .002114 | 35/36 |
| Crossed responses | .118703 | .086039 | .031545 | 15/36 |

At 32 the paired MSE reduction was .002639 [.000941,.004531] vs
random practice, positive in 10/12 training histories and still .001997
without the best history. It was .003200 [.001181,.005609] vs replay and
.029431 [.015569,.044822] vs crossed. It was only .000025
[-.000021,.000094] vs batch and .001067 [-.000062,.002836] vs nearest.
Intervals are the paired 95% bootstrap on independent histories from the
plan. No adjustment for secondary comparisons. The sequential advantage
over random changed by -.002963 [-.008923,.000147] from 8 to 32.
Better transfer did not establish better use of subsequent examples.

In the judge audit each policy purchased 384 practice replies across
histories. Within absolute signed margin .05 of the true boundary there
were 157 sequential, 24 random, 256 batch and 381 nearest. Proximity alone
does not rank the policies. All four identified the correct ordered inputs
on 48/48 practice tasks. For the sequential version the median effective
number of weighted hypotheses (1 / sum of squared normalized weights)
fell from 39.5 after one task to 3.5 after four. Three histories finished
below 1.1. This is concentration of the approximation, not proof of
certainty. All restorations matched.

On the 36 nested conditional tasks the original .041639 at 32 became
.022337 with sequential purchases alone, .013289 after recalibrating.
The latter beat the former by .009048 [.002551,.018347]. Calibrated
random was .015553, batch .012819. No reliable sequential gain over
random here. At 8, sequential was worse (.177033 vs .138165 random).
On 12 old tasks, all arms with learned operations got .001003 at 32.
The old operation remained available. There is no broad forgetting test.

An important reason to retain the early metrics: three outliers make up
94% of sequential mixed error at eight. The median was .00183 but the
worst was .77849. Late accuracy alone would conceal these failures.

## Cost

Each bank started with 1,280 distinct practice and selection rows.
Sequential, random, batch and nearest added 64 initial observations and
32 purchased labels across four tasks, plus 4,096 unlabeled offers.
Replay reuses existing rows. Recipients are additional and separately
counted. Each recipient fit scores 8,800 candidate/sign combinations.
The software computes the disagreement diagnostics even for control
policies. A cheaper dedicated implementation could skip them.
Across all 12 histories, 84 recipients, arms and controls the run used
197.55 process CPU seconds, including 58.78 to learn starting banks and
24.30 for calibration across arms. The first pilot used 47.46 and the
second 53.78 CPU seconds. Timing excludes imports, tests and analysis.
No all-in compute speedup is claimed.

## Verification and reproduction

At the repository root with the environment from [reuse.md](reuse.md):

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python evidence/test_probe.py -v
python evidence/test_assembly.py -v
python evidence/test_plastic.py -v
python evidence/probe_study.py 1376000 4 3 0 1 2 3 4 5 6 7 8 9 10 11 > practice_panel.jsonl
python evidence/probe_result.py practice_panel.jsonl
python evidence/probe_check.py practice_panel.jsonl
```

The archived JSONL is split into practice_0 to practice_3, three histories
per file. Use those paths in order in place of practice_panel.jsonl to
check the archived data without training. The audit reconstructs actual
coordinates and margins from the simulator seeds. It checks purchase
indices, replay parity, uniqueness and the mean losses independently.
Within a training history the draws, purchase order, and selected inputs
are deterministic for this CPU configuration. Timings are not.

The two exploratory files pilot_probe.jsonl and pilot_cal.jsonl are
preserved separately. They use the same two initial histories. The first
omits recalibration and the second adds it. Each has three old recipients.
The final protocol kept one old recipient and removed unused comparison
arms. The pilot implementation also passed unused offer arrays in the
zero-budget calls. Archived example traces include the first practice
task in each history and purchase IDs on all four.
