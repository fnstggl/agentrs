# Active falsification helps within a learned representation. A wiring change defeats it.

[Plan](plan.md) · [Locked caller](https://github.com/fnstggl/agentrs/commit/f032f549be316594c0695ff79d7537a40ac69c38) · [Verifier](../lab/ray_read.py) · [Results](results.json) · [Counterexamples](alias.log)

Hold G2. Retire the camera source. 16 new shuffled layouts, seven cases per layout. This tests one known wide blur under rewiring, with five other controls. It does not measure performance on a population of novel image operators. Practice supplied 192 labels per layout from separate single-axis operations. The learner inferred pixel groups and inherited a fixed intersection of those groups. No new graph after commissioning.

| Mean accuracy on commonly unseen images, percent | Blur with stable wiring | Same blur after wire swap |
|---|---:|---:|
| Live at 16 or replay 16 |93.59|91.19|
| Compact fit on live data at final cap |95.86|91.75|
| Same flexible refit with passive continuation |94.31|90.20|
| Same flexible refit with original buyer |95.26|91.54|
| Same flexible refit with open-loop design |96.72|90.33|
| Live through cap 32 |100.00|89.37|
| Fresh restart on live observations |100.00|89.37|

## What improved

The buyer now creates two positive affine rules fitting all preceding measurements with strict margins. The two disagree on the next purchased image. When the compact integer predictors reach consensus, the new buyer considers where all larger rules could still disagree, and minimizes the worst remaining number of ambiguous count vectors. The program computes the extreme rays of the feasible cone using integer arithmetic. An independent LP check used a different solver to test whether the opposite response was feasible at every distinct feature value on each declared stop. It also checked both pre-purchase forecasts against the history. This is verification within a model class. Neither the affine extension nor the search procedure was invented autonomously.

On all 16 stable blur cases an actual test falsified a nonempty unanimous compact class, between labels 21 and 27. An average of 28.3125 purchases sufficed for 7,129/7,129 correct commonly unseen responses. Across all possible inputs there was one miss at 70815, outside the common test mask. Exact on 15/16. All three registered paired differences in points clear zero on 20,000 whole-layout resamples. Versus compact fit +4.14 [3.96,4.32], passive continuation +5.69 [4.41,7.16], original buyer +4.74 [4.40,5.11]. Both alternative buyers were allowed 32 observations. The open-loop design obtained one exact solution. Compact and passive obtained none. Keep and invert stayed exact in every case. Cutting an input lowers stable blur to 85.03% but also hurts controls. Restoration was exact. Rebuilding from the same practice groups and answers in reverse order ties at both caps. The main improvement comes from choosing informative questions and relaxing the midpoint rule. There is no positive G2 restart or fixed-graph margin.

## Where it fails

Exchange the positions of one corner and the center after calibration. In 14/16 cases every feasible affine rule agreed across the full input space when the learner stopped. Each of those 14 answers was wrong somewhere. Both remaining cases hit the cap without exact recovery. More evidence **reduced** mean accuracy by 1.82 points [0.52,3.41] relative to replay. Even a perfect arbitrary output table must miss at least 36/512 images per layout. This lower bound is computed by grouping true labels at equal activations and counting the minority. There was a concrete swapped-pixel contradiction involving a purchased image in all 16 histories. Example 70810 observed image 78 with answer 0. Image 90 gives answer 1, with exactly the same learned counts (0,2,2,0). No refit on those counts can distinguish them. The buyer was searching for uncertainty only where the representation permitted uncertainty.

Next causal question on another source: can the learner test a supposed invariance directly by holding all its current features constant while changing the input, then split a group on a witnessed contradiction? Require a learned search or compression advantage over already retaining all inputs and the identical cold inference procedure. With deterministic replay of all prior computation at equal total work, reproduction is expected. Separate chronological replay from competing cold solvers and never remove either from reported controls.

## Reproduction and limitations

Run from evidence with single-threaded BLAS. Run python -m lab.ray_trial EMPTY_DIR 70810 70826 in an existing empty output directory and python -m lab.ray_read EMPTY_DIR. For published rows run python -m lab.ray_read rays and python -m rays.alias. Use python -m unittest test_rays test_quotient for mechanism tests. The reader independently recomputes the selection mask, compact predictions, old consensus, feasible witness pairs, determined outcomes and state conflicts. Accuracy for noncertified affine outcomes comes from the caller's isolated VM measurements. The 515 within-job distinct programs ran in 112 fresh interpreters. 3,158 live labels plus 3,072 practice labels, competing arms extra. CPU 99.35 parent plus 8.42 child seconds for the main trial, including other arms and grading but excluding design, separate verification and tests. No matched all-in compute claim. All failures and the first pilot remain. No change to the promotion ledger or later stages.
