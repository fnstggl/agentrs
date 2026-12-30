# G2 hold. Retire the self-generated circuit tasks.

Final method screen cdf99d8, records 47a84ab. One trained policy and 64
fresh practice tasks. All targets are generated in the same language,
so an exact solution exists by construction. This is deliberately a test
of finding one. No independent tasks or confirmations were spent.

| Arm | Correct of 57,344 | Percent | Perfect tasks of 64 |
|---|---:|---:|---:|
| Learned buyer, frozen 16 at either fit | 50,953 | 88.86 | 39 |
| Remove delayed signals | 16,600 | 28.95 | 0 |
| Trained blind buyer | 50,611 | 88.26 | 37 |
| Remove predicted outcomes from scores | 50,438 | 87.96 | 41 |
| Default stream | 51,505 | 89.82 | 39 |
| Transition coverage | 52,224 | 91.07 | 42 |
| Disagreement | 52,538 | 91.62 | 41 |
| Pooled same 16 | 49,916 | 87.05 | 38 |
| Repeat 16 with further editing | 51,550 | 89.90 | 41 |
| Add 16 with further editing | 53,244 | 92.85 | 44 |
| Fresh all 32 | 53,581 | 93.44 | 45 |
| Double-proposal fresh 32 | 54,163 | 94.45 | 45 |

The intervention altered purchases in all 64 cases. The sign-only
late refit changed no scores. Editing with new observations beat the
same proposal count with replay by 2.95 points [0.77, 5.74], consuming
more simulated ticks. Cold 32 beat the original lock by 4.58 points
[1.58, 8.31]. Live minus blind was +0.60 points [−3.46, 4.13].
Intervals are descriptive paired task bootstraps, 20,000 draws, one
prior, no multiplicity correction. The hand-coded disagreement policy
has the best observed net buyer utility. It does not have a demonstrated
positive lower bound over live here. Keep the cheap rival.

## What failed

Only 302 of 1,792 training-pair interventions improved final accuracy,
1,197 tied, 293 hurt. Among the 25 imperfect live exports, 20 failed
to reproduce paid observations. These 20 account for 5,776 of 6,391
errors. Even allowing the evaluator to choose any final survivor using
test labels after the fact recovers only 225 readings and one additional
perfect task. This is an upper bound on reranking, never a deployable
score. Five cases also fit everything and failed later. They need
disambiguation. A better selector cannot rescue absent solutions.

The population stores 12 genomes. The mutations are stochastic and
receive a scalar loss. They never derive the changes required to satisfy
a failed transition. Replace some blind resampling with direct constraints
on what a missing expression could have returned in each possible earlier
state. Preserve delayed effects through the intervention. Reject any
claimed repair that cannot replay the actual observations. Test against
ordinary exhaustive rewiring at matched cost before attributing gains.

## Checks and limits

Use python -B measure.py panel and python -B failure.py. checks2.txt
and breakdown.txt include all controls. Independent implementations
within the same project reconstructed 18,336 selected-offer forecasts,
1,792 response pairs and 2,112 scores. Chronological identity reproduced
all retained beams at the same checkpoints. The archive includes every
task, policy outcome, seed, incumbent, duplicate and early exit counts.
The complete failed proposal stream can be regenerated from seeds.

CPU in checks2.txt covers induction through serialization, including
simulated purchases for buyers. Rebuilds get paid records directly.
Forecast ticks are separate. The blind buyer computes rival outcomes
for auditing even though they are excluded from its decisions. Training
is shared and disclosed in prior.json and buyer_cost.txt. Whole final
screen timing is in elapsed.txt. No matched end-to-end efficiency claim.
No promotion. Leave this practice source closed.
