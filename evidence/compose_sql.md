# Recombination works. Learned sharing fails its controls.

[Design and frozen code](https://github.com/fnstggl/agentrs/blob/8bbf1e13ec266a1359e3fe44f54495104526b08c/evidence/compose_sql_plan.md) · [128 trajectories](compose_sql_data.json) · [All results](compose_sql_results.json) · [Reader](compose_sql_read.cjs)

This is a secondary analysis of the [SQLite measurements](sqlite.md). Earlier results on these databases were already known. No new executions of SQLite were needed. After losing the local executor I used the in-memory JavaScript runtime for this analysis. The same functions support Node from evidence/ (commands below).

We removed **all** reference databases with pairs 0, 4, 5 and 7. All methods see the same 48 remaining reference databases. Two of the four withheld pairs have leading columns a and b together, in either order, which never happened in the retained library. The others have previously seen leading pairs with different indexes. None of those target attributes go to the policy.

## What the algorithm does

For each reference database type we average the costs of three repeats. A hypothesis predicts a 112-entry work table by taking the first route from one reference type and the second from another. The controller can put weight on 256 such combinations. Five models of what must be shared range from copying one whole configuration to combining both routes independently. I supplied this decomposition.

From three repeats of 16 types, the learner estimates a prior over these models by withholding each index pair in turn. A likelihood for the first 48 costs gives each model a fractional vote, iterated with one pseudocount per model. In practice it put 57.6% on copying whole configurations, up from 41.8% with two repeats. New measurements reweight all hypotheses by a heavy-tailed likelihood on log work. The router chooses the lower mean cost for each of 32 unseen requests. It uses an average over hypotheses. The single best pair did worse.

The buyer uses expected reduction in cost of the remaining 32 routing decisions, less cost of the experiment itself. It approximates each outcome by 12 bins. It can stop. Continuations after stopping are scored separately. A forced replay must reproduce all routing decisions. The blind control plans using the initial mean reply for each probe. It is a simple preplanned control.

## Results

Excess above best possible routing, four probes, excluding the probes themselves. Columns one through four use identical paid evidence. Variance chooses different probes with the same learned reader.

| Test | Whole only | Learned sharing | Fixed independent | Single pair | Variance probes |
|---|---:|---:|---:|---:|---:|
| 64 fresh-data databases | 18.30% | 0.55% | 0.53% | 1.72% | 0.40% |
| 64 shifted databases | 25.15% | 10.60% | 9.00% | 16.01% | 2.42% |
| Novel leading pairs, fresh data | 35.72% | 0.08% | 0.08% | 2.17% | 0.06% |
| Novel leading pairs, shifted | 34.12% | 4.99% | 3.98% | 16.35% | 1.02% |

For novel pairs the paired reduction over whole lookup is 35.64 percentage points [28.60, 43.36] and 29.13 [23.45, 34.65]. For familiar leading pairs alone, the improvement vanishes in both panels. These intervals condition on the same four pairs, resampling databases within profile. They cannot establish transfer to arbitrary new pairs.

A fixed independent reader **beats** learned sharing on the shifted panel by 1.60 points [0.50, 3.02]. The extra practice criterion fails too. The learner has become more confident in an assumption that is sometimes wrong.

**Measurement quality and cost disagree.** Including the work of the probes, adaptive stopping averages 2.67 and 2.98 probes at 11.14% and 23.71% total excess. Forcing four costs 12.40% and 24.55%. The blind two-probe policy costs 11.43% and 41.18%. Against blind two on the first panel the 95% interval for the saving includes zero. The registered stopping criterion fails. Four variance probes cost 29.25% and 33.31%. The large shifted residual is concentrated in pair 4. Variance finds better routes there, at considerable measurement cost. All figures exclude 5,376 historical executions, method development and CPU planning. No all-in saving is claimed.

## Reproduction

```sh
node compose_sql.cjs > replay.json
node compose_sql_read.cjs > summary.json
```

The reader uses the published data by default. For the regenerated file use `node -e "console.log(JSON.stringify(require('./compose_sql_read.cjs').report(require('./replay.json'))))"`. The acquisition algorithm differs from the earlier sensor selector. This tests composition and value of evidence on the same SQL interface. It supplies no evidence that the machine independently invented the factorization or improved its own research algorithm.
