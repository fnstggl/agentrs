# Can experience teach how computations combine?

[Plan](motif_plan.md) at 02a1378 · [Memory](../swm/src/swm2/v3gpu/motif.py) · [Experiment](motif_trial.py) · [Audit](audit_motif.py) · [Scores](motif_results.json) · [Banks](motif_banks.jsonl) · [Practice](motif_practice.jsonl) · [Rows 0](motif_0.jsonl) · [1](motif_1.jsonl) · [2](motif_2.jsonl) · [3](motif_3.jsonl)

## What has to transfer

The earlier [routing experiment](weave.md) exhausted its four learnable preferences after four tasks. Here the counts of each local connection are exactly the same under every practice convention. What changes is the order in which they appear. The investigator has to infer a joint relationship between adjacent edges.

For example, a subroutine can receive an argument from a second subroutine. Which of its two arguments should be computed this way might depend on what will consume its output. For each middle operation we vary how its parent type and position predict the next child type and position. Each of these four contexts appears once for each of two middle operations. Each continuation also appears once. Thus the two histories can differ in their combinations despite identical true local counts. The inferred counts can of course be noisy.

Each practice task has 48 observations, four anonymous columns and three calls. The solver integrates out raw bindings, topology, operation assignments, hidden sign conventions and changes to a nonlinear gate. Its approximate posterior over 26,880 candidates contributes fractional counts C[q,i,j] where q is the middle operation, i encodes the parent and position and j encodes its child and position. A balanced tree has no such two-edge path. The learner never sees these hidden assignments.

The next task needs four calls using all five columns. Each of its internal paths contributes log(4 × (C[q,i,j] + .1) / (sum over k of C[q,i,k] + .4)) to the prior score. It affects early elimination, final weights, the next intervention and what gets exported. All 14 ordered shapes are available. The system can assemble a longer expression from repeated patterns. The primitive classes, program size, update, smoothing and question strategy were supplied by the implementer. This remains a specialized form of program induction.

The joint memory is 32 float32 counts, 128 bytes in addition to the shared learned operation bank. In the independent control we replace each table by the product of its estimated marginals divided by its total. Another arm sees a different pairing rule on the same practice inputs, operations, readout parameters and noise. Replay gets two distinct problems repeated four times. Flat receives no sequence preference. Fixed uses flat inference and the joint policy's purchases.

The 16 independent histories each include two aligned programs using the transition twice, a twin of the second with only the deepest transition changed, and one branched program independent of the convention. The twin shares inputs and noise but its responses may differ immediately. Practice and recipient scoring are separate. Each recipient is scored at 8 through 12 labels on the same 96 unused inputs. Intervals are paired percentile intervals from 5,000 whole-history resamples, seed 815. Groups are small and intervals are marginal. No history was replaced.

## What was learned and what helped

On the 128 hidden contexts, the most probable continuation was correct in 117 cases using a first-index tie break. Mean probability of the actual continuation was .705 for joint, .384 for replay, .256 for independent and .204 for foreign. The central question was whether that accurate inference actually improved downstream acquisition.

| Memory and purchases | 8 | 9 | 10 | 11 | 12 | Average MSE | Ended above .1 / 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full joint | .24414 | .19212 | .19727 | .16464 | .10472 | .18058 | 21 |
| Two repeated | .24410 | .19887 | .18630 | .17224 | .13277 | .18686 | 21 |
| Independent | .25147 | .20253 | .18140 | .17843 | .13967 | .19070 | 18 |
| Different convention | .26647 | .21846 | .18915 | .18531 | .12880 | .19764 | 23 |
| Flat | .24596 | .20483 | .17735 | .16648 | .13520 | .18596 | 19 |
| Flat on joint purchases | .24596 | .19948 | .17437 | .15805 | .11282 | .17814 | 22 |

**Both locked decisions fail.** Even on the aligned chains, joint's paired advantage averaged -.00423 [-.02724, .01838] versus replay and .00221 [-.01449, .01861] versus flat. On the independent branch shape, the prior caused mean harm .02351 versus flat, over the .01 limit. Full practice and flat inference on the same purchases differed by only -.00244 [-.01333, .00688] across all prefixes. The evidence does not establish that these stored patterns help the learner acquire new programs faster.

At twelve labels, a secondary contrast favors joint over replay by .02805 [.00277, .05986] and over flat by .03048 [.00017, .06914]. Joint still finished above .1 more often than flat. Its advantage over flat fell to .00810 [-.00585, .02726] on identical purchases. These diagnostics warrant a causal follow-up. They do not change the primary decision. The final collection did outperform refitting the initial collection on twelve rows by .12662 [.09153, .16678].

## Why did correct knowledge fail to deliver reliable transfer?

[Independent graph reconstruction](motif_judge.py) · [Wiring diagnostics](motif_truth.jsonl) · [Candidate replay](motif_attrition.py) · [Screen traces](motif_attrition.jsonl)

The joint prior captures repeated structure but only affects likelihood ranking. It cannot restore a graph that was discarded from further consideration. The solver has 107,520 possible signed graphs. It tries one central gate on all of them. Only 4,096 earn six more gate settings. Then only 32 get 125 finer edits. The underlying switch is nearly discontinuous. An approximately right graph with an inaccurate switch may look very wrong on a few rows.

I reconstructed every hidden target after scoring, verified every generated input and output, and checked the 1,536 recorded predictions against purchased responses. On all 64 active replays the purchases, forecasts and exported trees matched. Counting the exact literal generating graph (ignoring sign and parameter values), 40 survived the first screen, 50 survived the second including the protected incumbent, and 48 were present at least once among the eight exported programs. In 14 of 16 misses the correct graph was already absent before final fine fitting. The other two had little posterior mass. Only 36 correct graphs were within the first 32 signed ranks at the second screen before incumbent protection. Raising that cutoff to 128 would still cover only 41 at these same scores.

| Privileged diagnostic using the joint arm's twelve rows | MSE | Above .1 |
|---|---:|---:|
| Actual deployment | .10472 | 21 |
| Supply correct wiring, refit signs, gate and readouts | .05106 | 7 |
| Supply exact latent computation, refit readout | .00108 | 0 |

When the correct wiring appeared, average terminal loss was .04007 and 6 of 48 failed .1. When it was absent, average terminal loss was .29867 and 15 of 16 failed. These are selected subsets. The privileged comparisons give the solver information unavailable in actual use. Supplying the right graph changes the candidate distribution too. Similar computations can have different literal trees. The estimates locate two sources of headroom, wiring and continuous operation fitting, without a clean additive causal decomposition.

## An attempted repair on the same problems

[Screen](../swm/src/swm2/v3gpu/repair.py) · [Trial](motif_repair.py) · [Audit](audit_repair.py) · [Scores](repair_results.json) · [Rows 0](repair_0.jsonl) · [1](repair_1.jsonl) · [2](repair_2.jsonl) · [3](repair_3.jsonl)

A single row on the wrong side of a nearly discontinuous switch can overwhelm many correct predictions. For regularized squared error L, residual e and ridge leverage h including the intercept, the best score after refitting without one observation is L minus max over i of e[i]²/(1-h[i]). This can be evaluated from the original fit. A test compares it against explicitly deleting and refitting every possible row.

Try 48 gate edits on 512 wirings instead of six on 4,096. Keep 256 for ordinary fit and the best remaining 256 under the deletion score. Deletion only changes eligibility for a trial. All subsequent fits and exports use every purchased observation. Compare to using all 512 places for ordinary fit. The first two alternatives use exactly the original purchases. The third chooses its own.

| Screening | Average loss | Final loss | Exact wiring in final set / 64 | Ended over .1 |
|---|---:|---:|---:|---:|
| Original | .18058 | .10472 | 48 | 21 |
| Deeper gate search alone | .18634 | .13855 | 44 | 25 |
| One-error eligibility on original purchases | .14334 | .10964 | 51 | 17 |
| One-error eligibility, own purchases | .14444 | .10120 | 51 | 17 |

On original purchases, the change from deeper search alone to one-error screening gained .04299 [.01715, .07066]. With its own purchases, the proposed solver gained .03614 [.00474, .07200] over the original across prefixes, but only .00352 [-.02802, .03356] at the end. The average gain is exploratory. These are the very failures used to design the repair. No extra credit for the change in purchases, whose average effect was -.00110 [-.00987, .00736]. The method still sometimes removes the right program.

## Accounting and reproduction

The locked runs used 114.12 CPU seconds for the 16 banks, 167.59 for practice and 560.12 for 384 episodes. Each bank used 2,144 prior examples. Each of three structural practice streams per history used 384 exposures (384 unique for full and alternative, 96 for replay), 10,321,920 fits total. The factorized condition reuses the estimates. The locked recipients consumed 109,129,728 candidate fits, including rejects. Each episode uses 8 initial rows, four purchases and 48 additional affine fits for five graded exports and a frozen-set refit. The private-to-judge diagnostics here use public synthetic development problems only. Diagnosing literal trees took 2.20 CPU seconds, replaying the search 94.18 more and the repair study 306.97 more. The replay and three repair arms add 18,188,288 and 54,564,864 search fits respectively. The deletion approximation has extra arithmetic despite equal search counts. No claim of lower overall cost. A second pass through the GitHub records reproduced the primary means and aligned contrasts. All 49 local evidence tests passed.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python evidence/fork_banks.py operation_cache 15946000 {0..15} > /tmp/motif_bank_costs.jsonl
python evidence/motif_trial.py fit {0..15} > /tmp/motif_practice.jsonl
# Use the committed practice records for the locked replay.
python evidence/motif_trial.py test {0..15} > /tmp/motif.jsonl
python evidence/audit_motif.py /tmp/motif.jsonl
# Follow-ups use committed records for trace equality.
python evidence/motif_judge.py
python evidence/motif_attrition.py {0..15}
python evidence/motif_repair.py {0..15} > /tmp/repair.jsonl
python evidence/audit_repair.py /tmp/repair.jsonl
```
