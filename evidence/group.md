# Learning two recurring laws without knowing which device uses which

[Plan frozen before evaluation](https://github.com/fnstggl/agentrs/blob/82115a4007a4444356004b00a46c6170bcf4e9d1/evidence/group_plan.md) · [All comparisons](group_results.json) · [Batch verification](group_check.jsonl) · [Two-measurement diagnosis](group_oracle_results.json)

**More distinct practice improved the ability to learn new devices that reuse a hidden relationship.** A two-program memory cut error by 42% and 51% versus pooling the same observations into one program. The gain survived a common fit without any adaptively selected rows. Repeating the first quarter of practice failed to reproduce the gain. No substantial gain appeared for a third independent relationship. Both the repeated clustering and active measurement claims failed their separate requirements.

## What changed

The [earlier exam](end.md) contained a genuine ambiguity. Knowing exactly what one switch did was insufficient to infer an unrelated switch. The new exam keeps the same switch-practice budget but changes how experience relates to the test. Two rules recur in the practice population. One additional rule remains unrelated. All comparisons below are within this new exam.

Each history has 256 devices with six noisy switch readings apiece. Devices have independent signed gains. A new device can reverse every sign. A single value therefore tells little about which input relationships transfer. The [generator](group_stream.cjs) shuffles equal numbers of each kind within blocks of 32. The learner sees grouped readings, with no type labels or gain. It is supplied with two balanced memory slots. It does not discover that there should be two.

1. The [induction routine](group_spectrum.cjs) uses products of readings from the same device. The unknown gain enters as its square. It searches for subsets of switch bits whose joint behavior predicts other settings. A weighted sum of these signed features, thresholded at zero, is an executable program. The feature language and search algorithm are supplied. The actual subsets, weights and lengths are inferred.
2. The [memory builder](group_learn.cjs) fits the pooled program and learns a new one from the half of devices it explains least well. For each program f and episode it estimates a signed gain as the mean of y times f(x). It ranks devices by the difference in unexplained squared error, splits them equally and refits. Three additional refits of both programs follow the initial split.
3. In the [live investigator](group_panel.cjs), every candidate sensor graph is paired with both learned programs. The [reader](group_belief.cjs) tracks joint evidence over wiring, site, program, gain, strength and whether the old sign relationship applies. The measurement rule scores how much the candidate response distributions differ, weighted by their effects on other predictions. The investigator chooses among 120 settings at each step, updates on the actual reading, sums over programs to choose the graph and commits its more likely program. A new fit receives the executable graph and its observations. No fitted readout is retained.

All methods share an estimated base circuit, derived from earlier related work including a separate eight-row steady problem. The original single-source rule in the source cache is excluded. Counts in the tables are target observations only. They exclude source practice. The two supported recipients share wiring, magnitude, noise and initial readings. The only difference is which switch function applies. The new target settings never appear in practice.

## Independent recipient tests

A and B have 48 disjoint histories each, 96 supported and 48 unrelated recipients per panel, with 96 held-out questions per recipient. B changes the timing shift and strength range. Lower MSE is better. Pair the two supported recipients within history. Intervals use 10,000 history resamples stratified by ID modulo eight. These are pointwise intervals.

| Eight steady readings plus | A pooled | A two programs | B pooled | B two programs |
|---|---:|---:|---:|---:|
| 2 purchases | .07908 | .08541 | .08818 | .08237 |
| 4 purchases | .05518 | .03219 | .05426 | .02512 |
| 8 purchases | .04932 | .02868 | .05229 | .02576 |
| 16 common rows only, after selection with 8 purchases | .04823 | .02588 | .05330 | .02131 |
| 8 purchases and 16 common rows | .05125 | .02690 | .05257 | .02336 |

At 16 total target observations the paired gains were .02064 [.01118, .03026] and .02653 [.01553, .03866]. The two-program agent improved 39/48 and 42/48 history means. At common 24, removing the eight selected observations from fitting but keeping the selected graph, the gains were .02235 [.01484, .03027] and .03199 [.02053, .04465]. At two purchases neither panel established a benefit. Active four also failed to beat passive eight with the same memory.

### What caused the improvement?

| Method on supported recipients | A at 16 | B at 16 | A common 24 | B common 24 |
|---|---:|---:|---:|---:|
| Full | .02868 | .02576 | .02588 | .02131 |
| First 64 practice devices | .06804 | .07872 | .06671 | .07390 |
| Same 64 replayed four times | .06974 | .08442 | .07115 | .08172 |
| One pooled program duplicated | .04932 | .05229 | .04823 | .05330 |
| Pooled memory on full agent's purchases | .04891 | .05295 | .04748 | .05305 |
| Exchange only chosen program where both use one | .07083 | .08180 | .07021 | .08174 |
| Other twin's replies for selection only | .07097 | .08178 | .07039 | .08177 |
| Initial residual split alone | .02904 | .02500 | .02819 | .02520 |
| Best of four random splits by practice fit | .03531 | .03311 | .03423 | .03270 |
| Supplied training memberships | .02447 | .02455 | .02479 | .01982 |
| Same memory with trained input-only buyer | .02609 | .02992 | .02506 | .02754 |
| Same memory with passive measurements | .02499 | .02111 | .02616 | .02152 |

* **Practice passed.** At 16 the reductions versus 64 distinct devices were 58% and 67%. Against the same 64 replayed they were 59% and 69%. At common 24 both comparisons still had positive lower bounds. This compares two practice levels, with no evidence that improvement is monotone between them.
* **Choice of executable program passed.** In 44/48 and 46/48 histories the twins ended with different active programs. Selecting with the other twin's replies while keeping purchases fixed hurt performance. Exchanging just the selected program while keeping the original wiring and site was almost as damaging. Restoring responses reproduced each graph. This isolates the program choice from buying better data.
* **Repeated refinement failed.** The method beat random partitions. The initial residual split alone was competitive. The results do not establish that iterating was needed. The 42% and 51% figures are against the single-program control. The strongest two-program controls are close, and some have lower point estimates.
* **Active acquisition failed.** The full policy did not consistently beat passive or trained input-only selection. Passive eight was numerically better at 16 in both panels. The transfer benefit does not justify a claim that this planner is more efficient.
* **Unrelated recipients remained difficult.** At 16 the full versus pooled losses were .07027 vs .07015 in A and .08166 vs .08195 in B. Both panels met the prespecified upper harm bound of .01 at 16 and common 24. This is evidence of selective reuse under the tested conditions. No benefit on arbitrary new laws is established.

## Why two purchases were insufficient

[Post hoc intervention](group_pair.cjs) · [Action results](group_pair_results.json) · [Diagnostic substitutions](group_oracle.cjs)

Unknown signed strength makes a rule and its negative equally plausible. With two nonzero probes, the two rules can disagree in a usable way when their *relative* sign changes between the two settings. This happened on 44/96 histories under the original assigned addresses before accounting for zero strength. In a separate interface test the investigator was allowed to swap its second address with one of the first eight using only the two learned programs. It found a real sign contrast in 89/96 histories. It kept the same sensor choices, first reply and noise. Error improved from .08541 to .07918 and .08237 to .07455, but paired intervals included zero in both. Choosing a more diagnostic address alone did not solve the problem.

A second diagnostic used privileged information for evaluation only. Supply the true sensor tree and effect site while reselecting the program with the same evidence. Separately, keep the selected graph and substitute the closest of the two learned switch programs using hidden-law agreement wherever a site is active. Keep all learned operation estimates. Refit on exactly the same data.

| Two purchases after calibration | A | B |
|---|---:|---:|
| Actual | .08541 | .08237 |
| Supply only the better learned switch program | .06737 | .06518 |
| Supply true wiring and site | .04570 | .05331 |
| Supply both | .02722 | .03184 |

After two purchases the actual investigator matched the true tree and site in 45.8% and 38.5% of cases. After four those rates rose to 84.4% and 79.2%. The biggest early opportunity in these interventions was finding where the switch acts and which inputs it affects. The diagnostic cannot establish how much of that opportunity is attainable with two noisy responses.

## Verification and costs

The [batch replay](group_verify.cjs) reconstructs all 288 eight-purchase paths from logged indices and responses. It rebuilds both sets of graph scores from scratch, checks the committed graph and program to 1e-9 in score, and recomputes 864 deployed losses at 16, 24 and 32. Maximum absolute discrepancy was zero. Twenty program comparisons were tied within tolerance. On eight histories the optimized pooled learner also reproduced the original induction routine exactly. This is a separate code path within the same project and simulator.

Full training uses eight induction calls with 1,152 episode visits plus assignment scores. Random splitting uses eight calls with 1,024 visits and scores four alternative partitions. The pooled and initial split controls are cheaper. Each active arm evaluates 120 settings with 32 posterior samples for each of eight purchases. The live evaluation includes rejected alternatives, passive controls, forced replays and privileged diagnostics. Timing fields are concurrent measurements. No advantage in all-in compute, human comparison, recursive improvement, automatic determination of memory capacity or general discovery of arbitrary rules is established.

## Reproduction

From a disposable copy of the evidence directory with Node 24, the archived scores are readable without rerunning training.

```bash
node group_read.cjs
node group_pair_read.cjs
node group_oracle_read.cjs
node group_verify.cjs group_data_{0..5}.jsonl
node group_panel.cjs group_sources.jsonl > regenerated.jsonl
node group_pair.cjs group_data_{0..5}.jsonl > pairs.jsonl
node group_oracle.cjs group_data_{0..5}.jsonl > diagnostics.jsonl
```

The six group_data blocks contain 16 histories each. Each loss array contains 10, 12, 16, common 24 and 32 in that order. Each active trace records the candidate index, estimated mean, predictions under two sampled hypotheses and reply. The full programs are archived. Source estimates can be rebuilt with challenge_history.cjs then value_source.cjs on the listed IDs. Wall times vary.
