# Geometry checks and limitations

This is an internal development readback. It uses the original plan,
example artifacts from unrelated group 922, saved measurements, and
the scheduling and search descriptions. The simulator, compiler
pattern, transition interpreter, scoring, and posterior calculations
here are independent implementations. The tests use disjoint fixtures.
No fitting decision uses fresh goal scores in these tools.

From the evidence root, using the same project Python and NumPy, run in
Bash with a C++17 compiler.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
tmp=$(mktemp -d)
c++ -O2 -std=c++17 snap/review/read_library.cpp -o "$tmp/library"
"$tmp/library" | cmp - snap/review/read_library.json
export SNAP_STATIC_READ="$tmp/reader.so" SNAP_TRAJECTORY_READ="$tmp/reader.so"
c++ -O3 -std=c++17 -fPIC -shared snap/review/read_trajectory.cpp -o "$tmp/reader.so"
python -B -m unittest snap.review.test_read
python -B -m snap.review.read_exposure | cmp - snap/review/read_exposure.json
python -B -m snap.review.read_tape | cmp - snap/review/read_tape.json
python -B -m snap.review.read_tape active | cmp - snap/review/read_tape_active.json
python -B -m snap.review.read_tape rival | cmp - snap/review/read_tape_rival.json
python -B -m snap.review.read_active | cmp - snap/review/read_active.json
python -B -m snap.review.read_rival | cmp - snap/review/read_rival.json
initial=(plain cover local active)
python -B -m snap.review.read_deploy base "${initial[@]}" | cmp - snap/review/read_base.json
python -B -m snap.review.read_deploy base rival | cmp - snap/review/read_base_rival.json
python -B -m snap.review.read_deploy alt "${initial[@]}" rival | cmp - snap/review/read_alt.json
python -B -m snap.review.read_static "${initial[@]}" | cmp - snap/review/read_static.json
python -B -m snap.review.read_static rival | cmp - snap/review/read_static_rival.json
python -B -m snap.review.read_trajectory "${initial[@]}" rival | cmp - snap/review/read_trajectory.json
```

## Memory has an observable consequence

Every handle is reachable in one sample after reset. Its own location
wins strictly against home whenever the squared distance from home
exceeds 16. For the two exact ties (4,0) and (0,4), move one pixel
farther from home. This costs one at the intended handle and at least
four at every other nonhome handle by exclusion.

Let D be the difference of the nearest squared distances to color one
and color zero. Subtracting the squared norm of the pointer from both
minima makes each a minimum of affine functions with coordinate slopes
in [−30,0]. Along any grid edge D changes by at most 30. A path joining
two handles of opposite colors crosses zero, so some grid point has
absolute D at most 15. After preparing the nearest handle of either
color, the 16-unit credit at this common point forces that handle to
win. The two prefixes therefore separate Capture from every law depending
only on the current position. They can be padded with two trailing zeros.
This establishes existence using the layout and clean outputs. A buyer
would still need evidence to choose a distinguishing probe under noise.

The exposure check reproduces all 88 named graphs, the eight paired
history probes, all 16 changed-law collisions, and the best possible
postprocessing of each reported feature on these goals. Every measured
Capture layout also admits two first positions with identical first
color and a common second position yielding opposite second colors.
The independent examples in `read_exposure.json` give these under
`invisible`. A one-command separator against the particular paired
Nearest layout exists in all eight groups because the first sample
already gives home its credit. A first-reading difference alone cannot
demonstrate that a hidden state was carried across commands.

An examiner with a separate majority decision at every point reaches
.91435 mean Capture accuracy and clears .90 in six groups. The paired
Nearest map with a free two-output remapping reaches .91125. The original
divider with a free remapping reaches .62976. These use actual goals to
choose the best outputs per feature. The first result shows why reaching
.90 alone is insufficient evidence for a memory mechanism.

## Scores and decisions

The tape checker regenerates positions and noise, then compares literal
distance minimization with the vector recurrence, including four samples
per reset and all public prices. It checks the 32 prefix seals and both
required openings. It reproduces fixed forecasts from the earlier
polarity balance. Counting overtime and checking eligibility rely on
reported CPU and memory. The checks cannot recover process isolation or
historical clocks.

The D01 reader reconstructs canonical bytes, verifies types, charges and
delayed writes, and evaluates the actual graph for every input at every
admissible focus. The tables inside the reader are ephemeral verification
results. They are never released as programs. The reader propagates
these transitions through all purchased and fresh commands and compares
both state and output with the physical simulator. For each deadline
it refits the polarity from zero, preserves ties, checks raw feature
packing and compares each stratum, hit count and eligibility-adjusted
Q. For frozen graphs it requires byte-identical features at both heads.
A breadth-first traversal from reset over pairs of winner states and
every input either finds a shortest discrepancy or proves agreement
on all input histories. This compares the noiseless displayed bits,
including the chosen polarity.

Each per-law summary in the grade receipts gives the mean Q, mean
hindsight decoder upper bound, total Jump and Walk hits, then counts
at .90, exact specification plus polarity, exact goal prediction, and
all-input agreement. Each cell contains eight paired groups.

## Development screen result

All 200 acquisitions were eligible and the raw replies, opening
requirements and prefix hashes matched. Each tape used 32 resets,
128 positions, 256 coordinate tokens, 128 commits and 32 reads. In
aggregate the schedules used 89,600 moves and 25,600 replies. Largest
recorded acquisition CPU time was 1.585 seconds.

The 5,000 program records include the privileged references. All 7,600
grades matched, with four head ties and zero recorded misses. Fit plus
head cost at most 2.315 CPU seconds. Peak reported memory for this step
was 56,348 KiB. The clean-command equivalence check found 4,498 matching
grades, of which 38 used differing specifications or polarity. There
were no perfect goal matches with a separating longer path. These
counts include repeated deadlines, reference arms and simple controls.
An agreement on all commands for one pair does not demonstrate unique
identification by paid tapes.

Active agrees on all 1,200 informed choices. The reader checks each
of 30,000 proposals by recomputing the divider and exact optimal
balanced color subset in both orientations, adjusted order, weights,
synthetic words and noisy entropies. A second calculation groups by
four-bit reply before applying a bitwise likelihood kernel. This changes
the first maximizer twice at differences below 3e−16. Repeating the
public reduction order gives the same winning words, full score
digests and forecasts, including 14 ties. The nominated geometries
are supplied. No acquisition search trajectories are rerun.

For Rival the reader checks all prior-prefix seals and opening
predictions, including the explicit posterior reversal after four
zeros at home. For all 1,200 informed choices it checks forecast and
benefit quantization, the threshold posterior ratio, normalizations,
score ranges and meter increments. It confirms 1,460,400 query scores
including reevaluations, and checks relative geometry evidence against
all four final class masses on 400 Alt fits. It verifies released peak
and medoid links and utility ordering. This check conditions on the
particle geometry evidence. It leaves particle resampling, transfer
kernels, the numerical benefits of individual candidate queries and
the actual Rival argmax unverified. All delivered predictions and
reported D01 costs are checked separately.

## Library and reach

The original fixed-seed geometry library consumed an extra draw
whenever a contender tied the best. The disjoint witness opens as
required and then buys [0,3,0,3] fourteen times. With all-zero replies
the first two zero-credit geometries both achieve zero errors. Keeping
both opening replies all zero and then returning [0,1,0,1] instead
gives their best losses 28 and zero. On that second geometry position
37 beats home at point 3. The conditional tie draw changes the third
proposal, reproduced in `read_library.json`. Current style 2 uses
the earliest winner and no such draw, preserving the original seed
across both budgets for Library. The resulting location count for
8,192 geometries is 84,613. The other random stream uses separate
seeds at 16 and 32. Both profile colors from the paid responses.
The witness concerns the superseded version before campaign fitting.

The static reader reconstructs streams and checks 800 selected
Library and Random arms plus 800 decisions from the two cooling
variants. It checks the divider enumeration, early stopping, metered
work, paid scores, color choices, endpoint eligibility and minimum
versus central decisions where logged. For the first of eight groups
on every schedule, every law and both deadlines, it regenerates all
100 static banks by scoring 3,686,400 geometries and checking
their ordered endpoint digests.

The trajectory reader links all 800 entries of the five reach
archives to the bank logs and actual grades. It checks kept indices,
paired costs, best recorded fresh accuracy, tied best and selected
point. On the same first-group selection it repeats both kinds of
cooling in C++, including all 30 early stops. This covers 100 banks,
8,683,520 evaluated proposals, 4,140,742 accepted moves and 5,236
retained candidates after within-bank deduplication. The checks include
site draws, work, paid rank, calibration, synthetic context fingerprint
and medoid. A direct pairwise disagreement calculation supplies a second
risk check. For this sample it re-evaluates every candidate against
real goals and reproduces every reach field and forecast digest.
The other seven groups' unselected bank members are taken from saved
records. Both readers accept `--all` to extend the full replay to
every group. This increases runtime and yields different coverage counts.

The table gives hindsight gains available from choosing the best
retained candidate instead of the actual Consensus decision at 16.
The reader uses fresh goal labels only for diagnosis.

| Schedule | Nearest | Capture |
|---|---:|---:|
| Plain | .04065 | .02759 |
| Cover | .05021 | .04472 |
| Local | .04000 | .06417 |
| Active | .01721 | .01839 |
| Rival | .02958 | .01733 |

These differences apply to the measured sets with their supplied
readouts. They impose no limit on a different generator of candidates.
The registered 1/24 minimum concerns the no-growth comparison. There
are only eight independent groups across schedules and arms.
See [the conditional position calculation](read_hidden.md) for a
separate accounting of prior uncertainty.
