# Independent audit of the locked feature bounds

The diagnostic concerns the original anchor scan prefix, the same 128 goals per key and the stipulated conditional cloning experiment. It concerns real linear prediction followed by the stated sign, clipping and rounding. The review imports the independent width reader and no application code. Run from the evidence directory with NumPy on one CPU thread.

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest spacing.review.test_check_rank
python -B -m spacing.review.check_rank | cmp - spacing/review/check_rank.json
```

## Evidence reconstruction

Regenerate each signed anchor scan, including the branch from the two normal widths and the test for possible stopping after six other letters. Check the actual first 16 purchases against the scan transcript. For both changed laws on all eight keys, permute the five held positions in order and compute all line measurements via the independent matching recurrence. All 30,720 prefix replies matched the respective common histories. The 245,760 goal widths matched every stored table digest and the initial ordering matched each original scan. There are 30, 60 or 120 distinct suffixes per case, each equally repeated within its group.

At 16, sort each column and find the largest consecutive window of width at most two. These are exactly the rows on which a single unrestricted integer answer can succeed. A prediction is shared across clones of one case because the signed prefix and goal input coincide. Count missed rows at this optimum separately for all columns.

## Linear head

At the later deadline the width rows before clipping and rounding share a subspace of dimension at most three. In the two-row check the remaining two rows are n and b. In the four-row check all three feature rows can vary freely at freeze, but must then be shared across clones. Either 4 by 4 matrix of fitted values is singular. True widths here exceed two, so a correct prediction must have positive magnitude before clipping. Its distance from the unsigned true answer before rounding is at most 1.5 plus tie tolerance. The extra slack to 1.51 is conservative for the specified real head.

Let M contain the true rows, with J selecting the width rows. If a singular perturbation M + JE exists, normalize a null vector v to unit 1-norm. Then the infinity norm of Ev is bounded by 1.51. For invertible M this forces 1 ≤ 1.51 times the maximum of ‖M⁻¹Js‖₁ over sign vectors s, since every point of the unit box is a convex combination of its vertices. Strict violation certifies a missed width. The test is sufficient for conflict. Failure to certify need not imply feasibility.

The review evaluated every shuffled quartet with an integer polynomial recurrence. Start P = I. At step k take B = MP and a = trace(B)/k. Replace P by aI − B through step 3. At step 4 check B = aI exactly. For a nonzero this verifies P/a is the inverse. All four divisions are exact. A zero cannot pass the strict test. Each multiplication uses four products with entries of M at most 816. Bounds on the absolute entries of P after steps 1–3 are 4,080, 39,951,360 and 305 billion respectively. Even 100 times any final B entry and the signed sums scaled by 151 fit signed 64-bit arithmetic.

Replay the greedy order and check the credited width cells for disjointness separately in each test. Also verify every saved quartet using exact row elimination on the augmented matrix [M | J] with unbounded integer arithmetic and all sign vectors. The two calculations do not use the saved generator's cofactor implementation.

## Findings

All 737,280 candidate tests and the two greedy packings reproduced. All 17,730 saved pair certificates and 3,103 four-clone certificates passed individual rational checks. The complete summary matched byte for byte. Runtime was about eight CPU seconds.

| Law | At 16, unrestricted | At 32, n and b fixed | At 32, three free features |
|---|---:|---:|---:|
| Touch | 79,023 misses | ≥9,768 | ≥2,317 |
| Fuse | 65,711 misses | ≥7,962 | ≥786 |

Each column uses 122,880 cells per law. At 16 the entries are the minimum over independent column answers. The two later columns are separate lower bounds and cannot be summed. Their corresponding upper bounds are 92.05% and 98.11% for Touch, 93.52% and 99.36% for Fuse. Neither later result by itself excludes 90% on this experiment. The repeated suffixes and goals are deliberately coupled. No extrapolation to an unrestricted buyer, other information channels, a changed feature map, a population of fonts or a single realized deployment follows.
