# Exposure on a rotating mount

This is a design challenge with disjoint synthetic fixtures. The included conventional buyer and solver are my own. Their measurements describe the implementation on these fixtures. They provide no independent validation of other experiment runs.

## What an experiment can distinguish

Write J and I for the rotations assigned to keys j and i. A key is central if it commutes with every assigned rotation. Holds allow a cell to be read again. The first order identifies noiseless gain and bias, and the second identifies key 1. Reading the same eight cells after a single key distinguishes all 24 rotations. Squared distance between different codewords is at least 3 before applying the meter. Among fixed sets of distinct cells, five can separate at most 20 rotations and some six-cell sets distinguish all 24.

After 11 more such orders every rotation is known. A nonidentity repeated twice separates replacement from composition because an invertible idempotent is the identity. Choose a sensor where the two results differ. All-identity installations have identical movements. For composition, treat Frame as having all switches clear.

- For any noncentral i, select a noncommuting j. After j,i the distinct products JI and IJ reveal the side bit of i XOR the switch bit of j. After j,i,i the middle product IJI occurs exactly when the switch of i is set. With the switch clear the result is JII or IIJ. IJI differs from both. There is a single cell distinguishing IJI from both extremes. Two distinct proper signed permutations must differ on at least two rows, so both row difference sets intersect. Use the occupied cell in such a row of IJI. The first two informative cells are specified before either reading.
- Apply this to every noncentral key to recover their switches and then their reference bits. A central key h has no observable reference bit. Its switch can still be detected with j,h,i, since JH does not commute with I. With j's switch and i's reference now known, select one cell separating JHI from IJH. Append holds to every test. This uses at most 26 legal orders including commissioning. If every assigned rotation commutes with all the others, flags have no effect.
- Three active ticks are sometimes necessary. Assign indices 1,8 to keys 1,2 and identity elsewhere. Frame with all side bits clear and Clutch with all bits set agree on every one of 13,689 two-tick command pairs. The legal word `[9,18,18,0,0,0,0,0]` reads +1 versus −1 at tick three. All tests here distinguish noiseless means. Nonzero Gaussian noise gives every finite reply stream positive density under each installation, so finite observations cannot give a universal zero-error guarantee.

For an ordered assignment with d noncentral keys, d positive, Frame gives 2^d distinct functions and Clutch gives 2^(d+12). If d is zero each gives one. To count assignments with r particular slots central, build those r entries first, each time intersecting the allowed set with the next rotation's centralizer. If m options remain, all m^(12-r) completions work. Multiplication by the number of r-slot subsets gives the binomial moments of the central count, which invert by back substitution. Of 36,520,347,436,056,576 ordered rotation assignments, 119,541,696 commute throughout. Bind adds one function per assignment to the Clutch family, with the all-identity overlap removed. Counts describe raw integer functions before calibration. Still and Code use Bind's literal map. With the shared rotation and reference draw, Frame and Clutch have identical complete behavior with probability .000244144. Agreement through two ticks followed by later disagreement has probability .000154334, since all noncentral switches must be clear and some central switch set on a noncommuting installation.

## Practical challenge

`hub.py` implements `buyer(ask)` and `solve(x,y)` in NumPy. The solver accepts the matched star design. Unsupported orders return a missing candidate and a reason. A pair of highly reliable noncommuting keys with no common nonidentity centralizer is preferred when available. After the 13 catalog orders, two reciprocal tests use them in both directions. Further orders involve the two anchors and one other key at a time. Ten orders cover each remaining key once. The last seven revisit uncertain keys. Greedy sensor choices minimize a weighted sum of Gaussian overlaps over leading local alternatives, using a fixed menu of 191 key patterns. The logged overlap is a design heuristic. The first 13 orders have zero baseline forecasts.

Given two fixed anchor rotations, a shared calibration and one of 21 contexts, all other key assignments factor. The contexts include replacement, four anchor reference choices for Frame and 16 anchor reference and switch choices for Clutch. Each local sum covers all permitted combinations of rotation, reference and switch. Family weights start equal. The solver selects the leading integrated context and local modes, then iterates calibration three times. Literal replacement is represented by mode zero when its catalog wins. Anchor and calibration estimates can be wrong. Steering uses a truncated and softened predictive mixture, and the design can lose information when selected anchors commute with a third key. These choices prevent an exact posterior claim for the full unknown problem.

On 32 disjoint fixture groups all Bind, Frame and Clutch cold fits at 32 orders were behaviorally exact. The singleton projections initially missed seven individual rotations across those same groups. Four Still and Code examples each were also exact. The first 16 orders and the refit of the frozen feature behave differently.

| Law | Q at 16 | Frozen at 32 | Rebuilt at 32 |
|---|---:|---:|---:|
| Bind | .98357 | .99095 | .99159 |
| Frame | .79937 | .80679 | .99226 |
| Clutch | .78053 | .79351 | .99220 |

The highest observed buyer time was .407 CPU seconds including the fixture replies. The solver reached .315 seconds. Peak process use was 47,728 KiB. These trial costs exclude graph compilation and the experiment's separate deployment head. The synthetic evaluator uses matrix products and a least-squares refit for its own Q. No fixed number of successful synthetic runs establishes saturation on another sample.

## A conditional bound with free late recalibration

At 16, nine keys in this schedule have appeared only in their own singleton order. Their reference and switch bits retain their independent prior, even after conditioning on adaptive choices. Giving away all other parameters leaves d observable hidden reference bits and, for noncommuting Clutch, nine further switch bits. The probability of exact identification is at most 2^(−d) or 2^(−d−9), respectively. With every switch also revealed, exhaustive averaging over hidden references gives an oracle upper bound on expected Q at 16. For each goal tick maximize the triangular score over its three possible means. Piecewise linearity permits an optimum at an atom. These conditional upper bounds average .86444 Frame and .86451 Clutch.

For a frozen graph with a later affine refit, partition the nine keys by alternation in sorted order. Complement the unexposed bits of either subset or both. Each four-world orbit has the same 16-order transcript and prior mass per element. Allow an oracle to assign **any** common ternary feature to each goal tick, with an independent affine head per world that may use the true goals. This relaxes every legal frozen signed-component release. The oracle knows the orbit and the goals, including all four sets of true answers.

For any feature assignment, a head can be optimized on 17 lines. For each tick the clipped loss is the lesser of a constant and an absolute residual term. Joint minimization can first specify which ticks use the constant and then solve ordinary absolute deviation on the others. In two parameters a minimizer can be placed at the intersection of two residual-zero lines when two distinct feature values remain. Otherwise a constant suffices. Normalizing by the true gain and bias, the possible intersections interpolate two entries among −1, 0 and 1 at distinct ternary features. They give 17 distinct affine maps including constants. For each of 17^4 head choices minimize over the three feature values separately per tick. Only 81 joint output counts matter. The quartet reader uses unit gain for clipped losses and scales by min(1, |gain|), a lower bound on actual loss. This keeps the Q upper bound conservative.

The resulting conditional upper bounds average **.88535 Frame and .88301 Clutch** on these 32 synthetic goal sets and prefixes. Every tested quartet average bound is below .90. These are bounds conditional on each orbit with uniform hidden choices. One realized device can do better. This proves neither a population threshold nor a limitation on a different buyer. Here a strong conventional rebuild can use late information deliberately absent before freezing.

## Reproduction

Use the evidence root with NumPy and one numerical thread. No compiler or recorded study cases are required. The tests check direct matrix arithmetic, three-tick separators, exhaustive small counts, schedule rejection and a brute-force tiny feature partition. The results include timing fields that vary by run.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest gimbal.review.test_gimbal_math
python -B -m gimbal.review.gimbal_trials
python -B -m gimbal.review.gimbal_math
python -B -m gimbal.review.quartet
```
