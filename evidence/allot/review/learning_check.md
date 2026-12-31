# Practice and local-update replay

Independent development check of the [practice stream](../practice.md). From evidence, supply the 105 measured blocks from the original cache or rebuild them in a separate clean working copy using `python -m allot.practice`. That command also writes its own manifest with fresh timing. The review reads the original public manifest and takes the cache directory as an argument. Missing blocks fail. With the experiment's CPU versions of Python and NumPy run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest allot.review.test_learning_check
python -m allot.review.learning_check work/.cache/allot/practice >/tmp/allot_learning.json
cmp /tmp/allot_learning.json allot/review/learning_check.json
```

## Public information and charges

The reader reproduces source draws and actions from the public seeds with separate sampling code. For general lists it tries ordered request subsequences in descending size and checks their earliest possible slots. With a repeated side it uses the compatible count or the initial compatible prefix. It then compares all Gaussian readings exactly. Each measurement has one reset and one terminal action in addition to the listed bytes. The 105 uncompressed block digests, sizes and action charges match the public manifest. Local compression lengths and telemetry are checked against each local record or for plausibility. Wall time, consumption and process isolation are outside this arithmetic check.

| Split | Investigations | Readings | Actions |
|---|---:|---:|---:|
| Training, update | 1,000 | 32,000 | 232,126 |
| Training, binding | 9,000 | 288,000 | 3,546,000 |
| Held, update | 50 | 1,600 | 11,793 |
| Held, binding | 450 | 14,400 | 177,300 |

All 336,000 responses and 3,967,219 actions were accounted for. Each projection side has two through six nonzero weights. No pair of complete projection vectors recurs among the 10,500 episodes. In the binding episodes, 80 of 72,000 training and 8 of 3,600 held target pairs occur among earlier within-episode comparisons. This counts inclusion of a byte pair in the support grid, even if its individual answer was never isolated. Four training targets repeat a previous target pair in that episode. Each is a fresh paid reading. Holding out dense weights separates parameter assignments. It does not establish separation of all induced threshold functions or exclude recurring comparisons.

## What the local rule recovers

The checker decodes the 12 pair prices relative to the empty reading and independently solves the two-parameter ridge system. All 12,600 decoded comparison bits match the regenerated worlds. In 29 training and two held update episodes there is no positive catalog comparison, so calibration on those answered pairs has no slope information. The second opening is paid and omitted from this calibration.

Enumerating integer inequalities, including redundant constant cases, gives 150 different Boolean functions. Direct coefficient arithmetic reproduces the full 1,050 × 150 profile digest, all nine mixture reports, the 48-step EM updates and 137,376,000 charged cells including the extra early rotation. Mixed labels are compared only after calibration and simulation. The rotated control moves all 18 responses by one investigation inside successive blocks of 50 or the initial ten. Sign, intercept and rate are moved with those responses. This intervention therefore confounds equation credit and mismatched display calibration.

The same two representatives are selected using the first 10, 100 and 1,000 training catalogs. The first checkpoint already gives the final held minimum loss 10.10393. The final rotated and flat controls give 472.86884 and 4677.16742 respectively on that statistic. It uses the better of the two components separately on each held investigation with its mixed replies available. It does not measure a decision made before those replies.

Only 31 distinct output arrays arise across all 18,900 mixed inputs for the 150 grammar classes. Flexible and Queue agree on every mixed reading in 198 training and ten held episodes. Choosing the first lowest-loss component misnames 97 training and seven held mechanisms, all among the ties. The assignment counts on those tapes remain exact. The reported 618 and 382 training support counts cannot be interpreted as the true 521 and 479 mechanism frequencies.

### Inductive equivalence

Let A indicate compatibility, B that the old same-position cell differs from the old predecessor, C that the new predecessor differs from it, and D that the old predecessor is at capacity. The learned bit adds one to that old predecessor when the weighted sum reaches threshold.

* For Flexible, the old same-position and new predecessor counts are each the old diagonal count or one higher. A compatible pair extends the diagonal by one. Otherwise a larger neighbor survives. The learned tuple (1,1,1,0,1) computes exactly A or B or C.
* For Queue, if m requests have been served, the old prefix of length j has count min(m,j). At the next cell B implies D and C implies the absence of D. If m exceeds j then B and D require an increment. If m equals j only A determines it. If m is less than j only C determines it. Thus (1,1,2,1,2), (1,1,3,2,3) and (1,2,2,1,2) all agree. They differ on unreachable truth rows.

Starting at zero these invariants propagate for every slot. The finite check crosses the full set of 256 possible comparison masks with all 256 binary increment patterns for Flexible and all nine Queue positions for each of its three rules, including abstract combinations that a particular weight vector might never realize. Active signatures number 12 and eight respectively. The final probability of Flexible is .523610. Summing all three Queue aliases yields .476238. Equal priors over truth functions give different amounts of prior mass to these equivalent behaviors.

## Serialized graphs

For the deployment check the public decoded catalog is nested by threshold. Assign each request a distinct rank 1..3 in descending coverage order and each slot the number of admissible requests. The two sides then use the same three binary weights 1,2,4. The reconstructed 12 comparisons per cell case are checked before executing the mixed streams. This isolates update arithmetic without importing private weights into the rule search. The reader uses the actual D01 emitter under test and the separate typed interpreter from the alias audit. All 2,835,000 mixed-word executions match. Exactly 130 rules use comparison storage and eight eligibility gates. Maximum size on the common encoding is 17 cells, 194 nodes and 18,205 charged units.

Individual weight removals retain the threshold, then emit the corresponding canonical truth representative. Each positive weight of the two winning representatives changes real terminal outputs on a constructed alphabet of bytes 0,1,3 with both sides weighted (1,1,0,0,0,0,0,0). The receipt includes examples. Edited equations can violate assignment semantics, even returning two on one request. These checks demonstrate operational dependence under this geometry. They cannot establish discovery of the geometry, independent generalization to new dense bindings, or a performance advantage over the supplied algorithms. Training of a separate binding learner and deployment on feasibility groups are outside this review.
