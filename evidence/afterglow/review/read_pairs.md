# Independent Afterglow edit and alternative readback

Run in the evidence root with the project environment and the same BLAS
and NumPy build. The edit reader expects the public practice state
snapshots at steps 0, 1, 10 and 100 in the regenerated training tree.
Regenerate them with the public practice replay before checking, or supply
a separate training directory through `--training`. Missing states fail
the check. No fitted weights are included in these receipts.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest afterglow.review.test_read_pairs
python -B -m afterglow.review.read_pairs | cmp - afterglow/review/read_pairs.json
python -B -m afterglow.review.read_alt | cmp - afterglow/review/read_alt_counts.json
python -B -m afterglow.review.read_deploy edit plain cover single active rival | cmp - afterglow/review/read_edit.json
python -B -m afterglow.review.read_deploy alt plain cover single active rival | cmp - afterglow/review/read_alt.json
python -B -m afterglow.review.read_effect | cmp - afterglow/review/read_effect.json
```

## Reconstruction

For each of five purchase schedules there are 40 setups, with a frozen
decision at 16 orders and another decision rebuilt from 32. Comparing
the paid tape digests with the Reheat-minimum records links every
intervention to its parent. I regenerated all 89,600 legal ordered
changes for the 160 dynamic parents. Across all banks there are 268,960
program entries including the parent, its transposition, its single speed
or older-source change and the combination. Repetitions are retained.
I simulated each entry on the paid prefix and four generated orders
for 7,530,880 six-command evaluations. The simultaneous integer update
is independent. Feature arithmetic follows the registered floating-point
order to reproduce digests. The first two openings contribute to head
fitting. The measurement-change counts omit them.

The public sufficient statistics and parameter digests are inputs. I
checked the state hashes and symmetry, solved both ridge systems at each
practice depth, checked the normal equations, and recomputed the complete
score vectors, rounded decisions, no-edit ties and applied graph changes.
The no-edit option is explicit. A live pair must alter exactly three
entries, two in a permutation and one in a speed or older link. No
literal or Route parent changes. All 4,000 Edit records and corresponding
identity replays match. The reconstruction checks prefix integrity and
charge inclusion for each non-replay arm. Identity uses a fresh execution
bill. Original training episodes and optimizer trajectories are outside
this check.

The independent Alt check covers all 48,000 static alternatives, branch
selection under the recorded dynamic minima, and the 1,200 released
losses calculated by constrained least squares with sign fixed by the
openings. No fallback was necessary. The reported medoid differs from
the minimum in 78 decisions. Additional projection changes 51 medoids.
I checked exact swap-attempt and resampling counts, saved sample sizes,
the number of projection candidates, and bounds on order evaluations
and synthetic risk computations. The native chains, their unexposed
sample contents and internal projection comparisons remain inputs.

The existing independent [release reader](read_deploy.md) verifies
5,200 additional artifacts and 7,800 scores, including every head,
feature byte and graded deployment. No cap misses occurred. Maximum
recorded fit plus calibration CPU was under 1.349 seconds and peak
memory was 110,368 KiB. Historical resource measurements and chronology
cannot be certified by an archive.

## Effects after selection

The measured learner changed 152 of 160 dynamic decisions. Every such
change increased paid OLS mean squared error. On the paid tapes, 133
of the 152 changed decisions showed a departure from additivity in the
integer output of the paired edit. In 48 cases at least one reading
changed only when both components were applied. These are representation
effects. They do not imply better decisions.

`read_effect` holds each measured choice fixed. For explanation only it
also evaluates both isolated components on the same goals after fitting
a separate OLS head on the correct paid prefix. It supplies no held
outcomes to selection. The following figures average both dynamic laws,
five schedules and eight paired groups. Each row contains 80 dependent
observations. Harm denotes a Q reduction greater than .02.

| Endpoint | Parent Q | Pair Q | Mean change | Gains | Losses | Harm |
|---|---:|---:|---:|---:|---:|---:|
| 16 | .868080 | .855357 | −.012723 | 17 | 62 | 26 |
| Frozen 32 | .868677 | .854248 | −.014428 | 14 | 65 | 28 |
| Rebuilt 32 | .976074 | .946487 | −.029587 | 2 | 71 | 62 |

On none of these endpoints did a pair beat its parent while neither
isolated component did, using a 1e−10 tolerance. The mean interaction
at 16, computed as pair minus both single scores plus parent, is
+.002872. Positive interaction can reflect a smaller combined penalty
than a sum of separate penalties. The observed net effect is adverse.
These descriptive comparisons use the same development cases throughout.
