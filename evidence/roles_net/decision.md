# Earlier witnesses transfer. A three-entry support set duplicates all 96 acquisition histories.

[Plan](plan.md) · [Locked code](https://github.com/fnstggl/agentrs/commit/4534b76a6c6f93c8358b440a9d8818d01db8a625) · [Results](results.json) · [Matched changes](pairs.log) · [Separate arithmetic check](../lab/network_read.py)

Hold G2. Retire this source. Preserve the direct proof heuristic as a final-cap control, the single-gather deployment as an implementation control, and the coarse count of formerly inactive inputs as an early buyer control.

## What was learned

From 1,883 already purchased observations on 64 earlier recipients we extracted 96 new minimal sufficient link sets. Each had a paid success and paid failures ruling out every strict subset. Relative to the two earlier sufficient sets, the acquired triples are (1,1,1) ×20, (1,1,2) ×54 and (1,2,2) ×22. First is the count outside the old union, then sorted overlaps. An independent reader recovers the histogram by checking one-link deletions against observed negative supersets. The new system spreads the empirical mass over possible causes on each fresh layout. Unobserved roles get a nonzero reserve. The counting prior, symmetry assumption, acquisition score, DAG compiler and final witness minimizer are supplied.

32 fresh histories × 8 network variants. Primary 96 cases combine weave, chain and bypass. The first two were inspected in design but absent from the ingested histories. Bypass skips one old route entirely and was new to measurement. This is one histogram evaluated on synthetic wiring variations, not independent learning histories or independent source families.

| Method | Errors at 16 across 24,576 settings | Accuracy at 16 | Exact jobs at final cap |
|---|---:|---:|---:|
| Blind |1869|92.40%|19|
| Direct proof |1256|94.89%|96|
| Flat candidate mass |1047|95.74%|96|
| Size only |985|95.99%|96|
| Formerly inactive count only |945|96.15%|96|
| Uniform over observed support |951|96.13%|96|
| Full acquired histogram |951|96.13%|96|
| Rebuild on full evidence |951|96.13%|96|
| Raw address table on full evidence |951|96.13%|96|

Full versus proof at 16 gains 1.24 points [0.65,1.86]. Versus flat +0.39 [−0.04,0.81] fails the next registered comparison. Stop inferential credit. Descriptively, the support-only buyer makes the exact same sequence of purchases in all 96 cases. Retaining relative frequencies has no demonstrated benefit. Coarse inactive-count memory beats the full model on bypass, 222 errors versus 280. The direction reverses on weave, 697 versus 637. The value of retaining a more detailed abstraction depends on what changes.

## Focus on the changes

Across the 2,206 changed inputs, the full learner purchased 295 by 16. It answered 960 of the remaining 1,911 correctly. The other 951 account for all its errors. The data do not justify saying it solved 96% of the new behavior. Restricting comparison to changes neither buyer purchased, full answers 901/1823 versus proof 632/1823. Against inactive count, full answers 907/1835 versus 922/1835. These common subsets differ by comparator. At the final cap full correctly answered all 1,755 still-unpurchased changes. The direct proof heuristic independently solves all primary jobs at slightly lower mean purchases (29.18 vs 29.58). All arms with adaptive early designs switch to the same proof heuristic after 16. Open-loop keeps its fixed design.

The graph stayed fixed after 16. A terminal edge cut costs 5.90 points [4.72,7.06] at both caps and reversal restores each program. Keep and invert are exact. The separate move stress had 60 final errors, exact 28/32. Return had four errors, exact 31/32. These failures remain. Fresh restart and a fixed table each tie the full model. No chronology or architecture advantage. The example of a direct raw address lookup is a concrete falsifier independent of any philosophical argument about replay.

## Why the tie matters

With paid positives P, the frozen graph assigns one state to all confirmed positive inputs, one to all confirmed negatives and individual states to everything else. After validating or withdrawing the inherited causes, its fitted answer on x is positive precisely when some p in P is contained in x, up to polarity. At 32 no positive can contradict a prior negative under monotonicity. Previously positive cells stay positive. The remaining singleton labels can therefore be assigned directly by the same containment test. Batch order drops out. **Even without rerunning the learner**, a single fixed lookup of those values reproduces its decisions. Preserving distinctions fixed capacity but did not improve inference. The supplied monotonicity assumption matters here.

Run python -m lab.network_trial EMPTY_DIR 89501 89533 with a new directory in evidence and single-threaded BLAS. Run python -m lab.network_read EMPTY_DIR. The prior requires the earlier published freight rows. Run python -m roles_net.pairs for the descriptive comparison. The independent reader reconstructs the route equations, label budgets, addresses, changed cases, every arm's scores and cut from the published records. It does not recompute every acquisition logit. The first reader invocation preceded arrival of the last rows and yielded no score. It was repeated after all 32 histories completed. Main trial used 6,963 full-arm labels, 1,050 donor labels, competing arms extra. 2,252 within-recipient distinct VM programs, 16.93 parent and 19.84 child CPU seconds. Excludes upstream practice, design and separate auditing. No all-in speedup or promotion.

Next useful distinction: does a learned structure change the predictions obtainable under a restricted deployment budget when a direct truth table is no longer cheap? Preserve both the full-information cold replay and the strongest independent reconstruction. Avoid any change to the acceptance gates.
