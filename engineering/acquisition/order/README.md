# What does the order task require?

This is an independent NumPy diagnostic of the public order mechanism in [worlds.py](https://github.com/fnstggl/agentrs/blob/459326337c19a530f73f79c913b5cfbb58b7db1a/swm/src/swm2/v3gpu/worlds.py#L214). It uses new random streams, independent CPU code and public development assumptions. The original GPU investigator and the 12-model GPU ensemble are absent. Results here cannot be subtracted from their losses.

## Why this is hard

Each row has eight positions with four channels. Some trailing positions and channels are zero. Two random vectors select the positions where their scalar products are greatest. The hidden score is the difference of those positions. A separate 512-row sample sets class boundaries between distinct scores, after which the host randomly renames classes and replaces a small fraction of answers at random. Only the class count and the rows with observed labels reach the learner. The score is discrete and the position with the highest score can change abruptly.

Swap the positions of two different maxima. Their **values** stay fixed and their **addresses** change. A predictor based entirely on a permutation-invariant summary cannot distinguish the two examples. This is a mathematical obstruction for that representation. The GPU graph language does have positional operations. The experiment cannot show that the actual GPU search failed for this reason.

Single-channel tasks have an important degeneracy. Both projections are scalar multiples of one number. Whenever their signs agree they select identical positions. The whole law then has only one class, yielding zero loss without learning. We preserve those draws and separately show the subset with at least two classes.

## Experiment 1. Which observation is worth retaining?

We supplied the two-head linear selector family. The learner fits the directions and an arbitrary conditional distribution on the joint categorical state. It never sees the true directions, the correct addresses, or the score. The address learner is never told to subtract. Each candidate projection pair keys a table with counts n[s,c]. Use a symmetric Dirichlet prior of 0.25 per class. The forecast is (n[s,c] + 0.25) / (n[s] + 0.25 K). Rank candidates by the exact integrated categorical sequence likelihood conditional on their keys. A population search keeps the best 32 of 384 initial proposals, resamples and perturbs 192 at each of four stages with shrinking noise, then averages forecasts by tempered evidence. This is an approximate search, with no claim of exact posterior sampling. At each prefix we fit anew. There is no learned choice of which examples to acquire.

- **Address** uses the pair of winning indices.
- **Content** uses their winning magnitudes in eight support-quantile bins each. It has the same table capacity, proposal budget and scoring rule. It is deliberately invariant to row-wise position permutation. The quantile boundaries are data dependent, so it is an algorithmic control rather than an information-theoretic bound.
- **Random** uses the address code but replaces every refinement with fresh random directions. It still takes the best candidates by the same evidence, and the proposal count matches.
- **Offset** uses the supplied difference of winning indices. This stronger and more specialized prior effectively hands over a central part of the answer.
- **Kernel** uses standardized flattened inputs, an average of linear and Gaussian kernels, and ridge regression with two penalties and four temperatures weighted by leave-one-out log score. This ordinary comparator sees positions and differs in compute. It was specified independently of the GPU comparison.

Each task contributes one mean negative log likelihood on 256 new rows. Use all five nested support sizes. Report the other loss minus address loss with approximate paired 95% normal intervals across worlds. The second panel replaces the relative-offset rule by an independent random codebook on joint addresses and regenerates cutpoints and labels. This tests a different relation on known keys. It cannot establish transfer to arbitrary mechanisms.

## Experiment 2. Can other tasks teach which addresses to share?

The same ordered pair of selector outputs defines one of 64 states. Use four practice streams, each with 64 order tasks and 512 labeled rows per task. Draw 512 pairs of directions per practice task. For each pair form its learned 64-by-K conditional probability matrix, centered by the uniform class distribution. Sum the resulting Gram matrices weighted by tempered evidence. Average over a global exchange of the two roles, since the evidence does not identify their order. Accumulate the matrices over practice tasks, add 0.25 times the identity and normalize to unit diagonal. Only this matrix transfers. No class correspondence, source labels, or query rows transfer.

On a target, score 256 different candidate direction pairs with the corresponding kernel, ridge 0.25, and leave-one-out predictive fit. Average the best 48 with tempered weights. This simpler fixed population differs from Experiment 1. The unpractised kernel is identity. The shuffled control permutes the 64 state labels of the final kernel with the same permutation applied to both axes. All practice checkpoints use identical candidates for a given target. At each budget, compare to zero and shuffled experience. Uncertainty is a paired t interval over the four independent stream means. Four streams give limited precision. The mean is conditional on this hand-supplied mechanism family.

## Reproduction

Run from this directory with Python and NumPy. The recorded TSVs suffice to verify summary arithmetic. The JSONL files are scratch inputs that full reproduction creates with exclusive mode. Use a clean copy to rerun.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest test_order
python -B report.py --verify
python -B probe.py draws.jsonl --seed 49101 --count 48
python -B transfer.py 318652 32 transfer.jsonl
python -B report.py
python -B report.py --verify
```

See PLAN.md for the development commitments. probe.tsv stores the per-world scores in nats, active dimensions, class count, noise probability, input style and aggregate per-arm CPU seconds over all prefixes. The independent flag marks the random codebook task. transfer.tsv stores paired scores and cumulative CPU time within each stream. Timings are for this implementation only, include neither method design nor GPU costs, and vary by host.

## Experiment 3. Revoking trust in an old representation

The first transfer experiment showed both improvement and damage. In a second, disjoint panel of 4 × 32 paired worlds we therefore ask whether the learner can reduce reliance on its own prior when evidence turns against it. The two hypotheses are the kernel learned from practice and the identity kernel. Start with equal weight. After 2, 4, 8 and 16 labels, predict the next block of the same size using each kernel. Add each model's log probability of those subsequently observed answers to its log weight. Normalize at the 8- and 32-label checkpoints to mix both predictors refitted on all acquired labels. This is a predictive likelihood heuristic with conditionally independent block forecasts. It can overconcentrate when rows are correlated given the history.

The crossed control supplies the trust weight from the other mapping of the same task, leaving the actual forecasts untouched. A second control simply averages both sets of probabilities. These comparisons isolate adaptive trust from owning a larger bank. A single expert is cheaper to evaluate and a fixed mixture can avoid intermediate forecasts. We charge the same labels to all methods and report whole experiment time. There is no evidence of compute savings from this comparison.

Use the thread settings above and run `python -B reject.py` once in a copy without reject.tsv. The committed rejection summary can be checked with `python -B reject.py --verify` alone.

## Results and boundaries

Mean natural-log loss on 48 matched worlds. Columns use the same observations and test examples, with different prediction procedures.

| Budget | Address | Content | Random address | Generic kernel | Supplied offset |
| --- | ---: | ---: | ---: | ---: | ---: |
| Order, 8 | .995 | 1.002 | .946 | 1.110 | 1.006 |
| Order, 32 | .766 | 1.015 | .763 | .889 | .587 |
| Order, 2,048 | .260 | .812 | .461 | .626 | .238 |
| Random codebook, 32 | .760 | 1.193 | .788 | 1.007 | 1.263 |
| Random codebook, 2,048 | .267 | 1.027 | .492 | .701 | .793 |

These address improvements can be large. The main 32-row improvement comes from knowing that addresses matter. At 8 rows adaptive search even lost to random, and at 32 it tied random. At 2,048 rows refinement helped substantially. The data contain three one-class order worlds, left in all order means. The codebook tasks have no one-class draws in this panel.

In the transfer panel of 128 tasks of each kind, at 32 examples the losses after 0, 4, 16 and 64 prior tasks were .707, .583, .548 and .538 on order, and .741, .780, .807 and .817 on codebooks. A prior from order harmed unrelated mappings despite identical selector structure. The gain over 0 for order was .169 with an interval from .138 to .199. This result uses 32,768 source labels to learn a prior for each practice stream.

In the new paired rejection panel the mean weight given to learned knowledge rose from .558 to .806 between 8 and 32 labels on order, and fell from .362 to .225 on codebooks. The mean 32-row loss across both was .62749, compared with .65524 for a fixed equal blend, .65998 for always trusting practice and .69134 for ignoring it. Swapping only the prior weighting between paired mappings worsened loss by .07460. The gate still lost to prior knowledge of the right choice on each family by about .006. Generalizing this outcome would require richer tasks, a learned selector representation and an equal-compute comparison against stronger baselines.

Post hoc sensitivity check in `challenge.py` (run `python -B challenge.py` after rejection). On the 111 pairs where the number of classes was identical and at least two, the online loss at 32 examples was .70623. The best constant weight from 101 choices *using these same evaluation labels* was .74, giving .73109. The observed advantage had the same sign in all four streams. This is descriptive evidence that a single global calibration weight or the class count alone is insufficient on this panel. The calculation regenerates both forecasts and checks their combined loss against reject.tsv. It uses the same panel again and is not independent confirmation.
