# Can an agent recognize a missing distinction and carry the repair to another case?

**D09 development hold. Historical G2 failed. No locked G2-v2 claim.** Read [the Codex handoff](CODEX.md) to resume. This directory is additive. It issues no promotion and does not supersede the concurrent studies in `interlock` or `residual_lab`. The data are synthetic. No human comparison, broad transfer, efficiency win or recursion follows.

## One falsifiable repair

In the [anonymous-ID simulator](traffic.py), a device reads six symbols and returns one bit. Symbol equality matters. Names have no arithmetic meaning. A transaction may be forwarded on a cache miss, or an ordinary hit may be invalidated by concurrent changes. The same eight initial answers fit a device with no exceptions. The two mechanisms and controls have permuted roles. The host supplies neither the mechanism identity nor a correct program to the inference procedure.

Read the first two records of [the 64 incremental replays](streams/trace.jsonl). Number event positions from one. On the forwarding example with seed 50 the preferred initial rule asks whether positions 2 and 5 match. At purchase 11 the chosen transaction is [0,1,1,2,0,2]. Its positions 2 and 5 differ. The prediction is zero. The answer is one. An earlier transaction [2,2,2,2,3,2] with the same comparison result gave zero. No mapping of that comparison alone can fit both. In fact purchase 11 falsifies the entire class of single comparisons.

By purchase 16 the chosen program returns one when positions 2 and 5 match **or** positions 2 and 3 match while 1 and 4 differ. The 146 surviving alternatives count support and function pairs, some equivalent on legal inputs. The program is exact on all 156 unpurchased equality patterns. On the corresponding newly wired recipient it gives 179/179 after eight tests, versus 153/179 after deleting it. This single example was inspected after the study.

The other device on that seed is instructive. Its 16-step program tests positions 2 and 5, gated by a match of 1 and 3 or 4 and 6. Query 17 breaks the program. It returns the same feature on [2,2,2,2,3,2] and [0,0,1,1,0,0] even though their answers differ. The late program adds the previously missing comparison of positions 3 and 4. Swapping just receipt 17 preserves the earlier choices and changes the next program in [the regression test](test_tags.py).

## What runs

1. [tags.py](tags.py) constructs candidate partitions of histories by pair comparisons. A partition that merges opposite paid replies has an irreducible error. The first design trains a neural ranker on independent one- and two-input bit tasks. It learns from success on later questions. A fitted scorer cannot fix a missing signal. On that buyer, 13/16 forwarding and 16/16 invalidation selections could not express the true response even with an arbitrary output fit.
2. [weave.py](weave.py) measures 512 short practice devices under all four settings of two inputs. It smooths the empirical frequencies of their response functions. It recursively combines these local functions across disjoint sets of up to four comparisons. It sums prior mass over alternative ways to construct the same function on the same support. Both output polarities are allowed. The prior is uniform across support sizes, then uniform over supports of that size. The scoring distribution gives each distinct equality pattern equal weight. Tables are transient search objects.
3. Opposite evidence eliminates a proposal immediately. Among affordable unobserved patterns the learner asks for a response with maximum predicted variance. It emits one surviving computation minimizing expected disagreement with the surviving distribution. These search, intervention and compilation algorithms are supplied. Practice affects probabilities and hence both choices. The learner does not invent a new instruction set or its own update algorithm. The engine still assumes equality, small supports, determinism and a fixed horizon. This is a finite program-induction experiment.
4. [trace.py](trace.py) reconstructs that loop with the real buyer and the sequentially filtered population. It replays every purchase, compares to the fresh solver in the same language at each cap and executes the D01 VM on every distinct pattern. [witness.py](witness.py) locates contradictions on the evaluator side. Its findings never enter the proposer. [read_tags.py](read_tags.py) independently derives the grammar counts and regrades the exported expressions.
5. [tagtransfer.py](tagtransfer.py) sends only the selected expression with its public interface across a recoding, slot permutation and private role exchange. A separate donor-blind buyer chooses eight queries. Each donor competes against a fresh pooled fit on those exact replies. Rebinding enumerates up to 720 slot permutations, allowing polarity reversal, rejecting inexact fits and preferring fewer changes. That rule is engineered. The root mutation can sometimes be equivalent under rebinding. Misleading donors from the other mechanism are separate controls.

## What happened across all wirings

[Design and cause of revision](IDENTITY.md) · [pilot](streams/pilot.jsonl) · [first design](streams/development.jsonl) · [same transcripts, additional solvers](streams/cross.jsonl) · [second design](streams/v2.jsonl) · [buyer controls](streams/ablate.jsonl) · [first transfer](streams/reuse1.jsonl) · [second transfer](streams/reuse2.jsonl)

All four strata, including unchanged and simple recoding, were run at seeds 50–65. One history and two structural types limit inference. Scores average over wiring seeds. Each problem has 4,096 raw legal transactions and 187 patterns up to renaming. The 32 purchases cover 31 patterns because commissioning contains two uniform transactions. Both fits use the same 156 never-purchased patterns. The raw complement has 4,064 transactions. Treating patterns or renamings as independent samples would overstate precision.

| Same second-design transcript | Forward | Invalidate |
|---|---:|---:|
| One comparison at 16 | 80.13% | 91.03% |
| Pooled conventional fit at 16 | 96.03% | 92.55% |
| Earlier neural ranker at 16 | 96.35% | 87.82% |
| Composed, uniform local frequencies at 16 | 95.07% | 88.66% |
| Composed, scrambled practice at 16 | 95.43% | 88.06% |
| Composed, measured practice at 16 | 93.91% | 93.95% |
| Same measured graph, fresh readout at 32 | 93.91% | 93.95% |
| New measured graph at 32 | 100% | 100% |
| New conventional fit at 32 | 100% | 100% |

All 32 measured programs fit their 16 answers. Only three were globally correct. Another 29 encountered a later paid contradiction. The 16-program average on raw unpaid transactions is 93.64% and 93.68%. The unchanged and recoding controls reach 100% with measured composition at both budgets. Compare [pool.py](pool.py), a Bayesian conventional prior over arbitrary functions of at most four relations that accounts for unreachable settings and their legal input multiplicities. It receives every purchase. The learned procedure would also have to beat other eligible rivals on independently locked panels. This source is saturated for a strict 32-rebuild comparison on the observed main schedules. It cannot promote.

The new buyer and scorer are crossed in [ablate.py](ablate.py). On the common unpurchased intersection across three buyers, measured versus flat scoring on the measured schedule yields 94.98% versus 95.96% on forwarding and 95.13% versus 89.78% on invalidation. With flat buying and the measured scorer the two results are 96.63% and 94.70%. The evidence does not favor one policy on both tasks.

| Eight independently chosen receiver probes | Forward | Invalidate |
|---|---:|---:|
| Fresh fit without donor | 80.34% | 83.52% |
| Measured 16-step donor | 79.05% | 89.73% |
| Root damage of that donor | 78.00% | 75.14% |
| Misleading 16-step donor | 78.77% | 72.66% |
| Diagnostic 32-step donor | 86.73% | 95.81% |
| Misleading 32-step donor | 75.70% | 65.54% |

There are 179 unseen patterns per recipient. Restoration is exact. With 16-step transfer the exploratory paired differences versus deletion are −1.29 and +6.21 percentage points. A descriptive 10,000-draw percentile bootstrap over 16 wirings per class, seed 302, gives [−7.23,+6.15] and [+3.00,+10.51]. These are unadjusted, conditional on a single study. They cannot be used as gate intervals. The 10.86 point loss on invalidation with a misleading 16-step donor is a material failure.

## Earlier evidence retained

* The historical scoped case allowed only one use per variable in each formula. [scope.py](scope.py) expands the grammar from 17,376 to 18,176 classes. A fresh conventional competitor in [cold.py](cold.py) solves 896/896 changed goals on the information transcript. This is a ceiling check.
* [PLAN.md](PLAN.md), [PLAN2.md](PLAN2.md) and [REUSE.md](REUSE.md) record the ten-bit approval workflow. The original neural ranking and completion study, a two-step buyer trained from 2,087 forks, symmetry-based completion, strong pooled rivals, unhelpful transfer, corruption diagnostics and post-hoc fixes all remain. On the first entropy transcript, a 92.34% late rollback score hid zero correct predictions on 19 missing relevant combinations, each replicated by 64 nuisance assignments. Both learned and fixed transformation weighting reached 19/19 with the same learned support selector. That contrast cannot establish a learned completion advantage.
* The original entropy buyer counted duplicate forecasts. The trust model had seen narrower programs and another fallback. [live.py](live.py) uses duplicate-resistant voting, a model retrained against the deployed alternative and an explicit veto against contradicted reuse on noiseless tasks. Legacy paths are kept for replay. [diagnosis.json](diagnosis.json) records that all 64 structural 16-step programs fit their readings but discarded an essential variable. Late generation solved 63/64. A consistency-only baseline matched transfer on both aligned 32-to-8 tests. A misleading rollback donor cost 5.36 points on the other mechanism.
* [data/manifest.json](data/manifest.json) covers the archived synthetic JSON including preliminary smoke and pre-tie-fix variants. The final decisions, interventions, failed tests of hypotheses and controls are retained. The two earlier numerically unstable variants are historical records only. Reproduction targets the final deterministic variants. [records.py](records.py) joins the base64 parts and validates the uncompressed archive. Reported times exclude some evaluator, warm-cache, practice or process costs. They establish no compute win.

## Reproduce

From the repository's evidence directory. CPU only. Tested with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Use single-threaded BLAS. Supply unused scratch paths for full reruns.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s revise -t .
python -m unittest work.test_screen
python -m revise.report --panels
python -m revise.diagnose | cmp - revise/diagnosis.json
python -m revise.read_tags
python -m revise.tagreport --repeat
python -m revise.witness | cmp - revise/streams/witness.jsonl
python -m revise.trace | cmp - revise/streams/trace.jsonl
bash revise/reproduce.sh /tmp/agentrs-approval-new
bash revise/rerun_streams.sh /tmp/agentrs-identity-new
```

The first full script refits the calibrated models and compares the nine final archives except timings. The second refits the identifier learner, regenerates both schedules, all controls and both receiver runs, then checks the actual incremental replay. No archived weights, pretrained model, external service, sealed data or human participant is required. The pilot harness originally indexed compressed patterns by raw IDs and errored before producing a result. The repaired scorer maps IDs to patterns. Separate replay processes originally warmed different catalogue caches. The reproduction check now starts each transfer cohort cold and compares every field except CPU timing.

## Scientific disposition

D09 stays open. Retire both sources for superiority testing after the two changes. An independent reader can confirm recorded arithmetic without proving hidden access never occurred. Simulated wiring repeats do not establish new classes. We have no independently preregistered confirmation, complete all-in price parity, two untouched panels or outside approval. The weak 16-step representation, loss to a valid rival, saturation at 32 and negative transfer each independently prevent a pass. No downstream stage is released.
