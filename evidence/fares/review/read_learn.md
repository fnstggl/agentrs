# Practice signal and checkpoint checks

These checks use the training receipts and local tensor snapshots. They import no learner or meter modules, create no new orders and export no weights. Run from the evidence directory with the original checkpoints available.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m fares.review.read_learn | cmp - fares/review/read_learn.json
python -B -m unittest fares.review.test_read_learn
```

The reader reconstructs all 3,200 practice batches of 25 from the documented seed streams, with independent expiry arithmetic. Prefixes, validation prices and targets match every one of 6,400 optimizer rows across the paired training conditions. All 64 local checkpoint fingerprints, identities, storage sizes, saved row histories and segment endpoint hashes agree. The 80,000 distinct installations comprise 25,775 with 12 routes, 27,350 with 16 and 26,875 with 20. The two conditions use the same evidence and are charged separately. Each totals 2,560,000 orders and 66,560,000 moves. Recorded CPU sums, including initialization and available storage operations, are 59.216 seconds for original credit and 48.315 for shuffled credit. Original history zero restarted at 1,000 episodes. Its receipt records reinitialization and load fees with that checkpoint's earlier write time missing. Time and memory fields are declared measurements.

## What the gain measures

Four repetitions of a duration-four then duration-one pair isolate the two route histories. Each duration-four gap expires all tickets. The anchor bill is four and the other bill is four or eight. The timing edit uses one route at spacing two, giving a total of one with renewal or four with issue-only validity. These identities hold at both practice lifetimes. The reader tests them before applying any interpretation to the measured credit.

The estimate uses one minus capped absolute error divided by four. The route gain compares predicting the measured anchor against eight on the second measured price. The timing gain compares predicting one against the measured anchor. With clean replies the two targets are ±1 and ±.75 respectively. Summing all 81 pairs of possible noisy measurements gives the following exact conditional means.

| Relationship | Expected gain |
|---|---:|
| Shared group | .850000 |
| Distinct groups | −.841796875 |
| Renew | .6459375 |
| Issue only | −.618750 |

Among 560,000 route contrasts, 110,373 shared a group. There were 30,516 wrong-sign labels and 21,896 zero labels. Within-episode unordered contrasts had 15,815 repeats beyond the first occurrences. The 80,000 timing labels included 4,791 wrong signs and 2,599 zeros. Shuffling moves complete target rows within the batch, preserving their internal dependence. It moved 76,795 installations while leaving 325,922 of the 640,000 individual scalar values numerically unchanged, including coincident matches.

The third practice order is itself a timing probe at a possibly different route. Classifying a measured absolute bill at most two as renewal was right on 75,460 of 80,000 episodes. The feature code explicitly isolates these same-route, all-spacing-two readings. All 40 Active, Pairs and Star prefixes had that exact feature at both caps. Plain and Rival had none. Rival's six repeated boardings followed by a distinct pair still contain a timing cue. Clock performance can therefore reflect reading a direct test, with a feature availability shift across buyers.

## What was independently reproduced

At updates 1, 5 and 41 in each history and condition, the reader reconstructs all 48 pre-return commitments, then draws the validation returns and checks all eight loss components, parameter gradients and next weight hashes exactly. It uses a dense incidence calculation and functional tensor arithmetic on the 0, 100 and 1,000 snapshots. This covers the first update after each available starting checkpoint. The remaining rows receive complete input, observed price and return checks plus history binding. No full optimizer rerun is claimed. The submitted update computes its forecast digest before calling its single-use validation closure. Receipts are persisted later, so the matches establish reproducibility and data sufficiency, without time attestation.

For the first group's Issue history at both caps on five schedules, the reader compares local, trained and shuffled forward passes with separate double-precision matrix algebra. Across 30 passes the maximum absolute difference was below 1.13e−7. Renaming all input routes and reversing the common display sign preserved the corresponding results. The deployment test checks the Active local and trained incidence hashes, rounded edge values and clock preferences against four actual recorded offers. Synthetic checks cover clipping, repeated timing, noisy contrasts and tampering with commitments, returns and gradients. No release grade, holdout performance, native proposal search or gate decision is evaluated here.
