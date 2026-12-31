# Reconstructing the two decisions

Run at the evidence root after regenerating practice checkpoints from
the recorded practice sessions. The verification reads the four sets of
sufficient statistics at 0, 100, 1,000 and 10,000 devices per group.
Supply another directory with `--snapshots` if needed. The checks require
those exact checkpoint hashes and use the original numerical environment.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
tmp=$(mktemp -d)
export SNAP_TRAJECTORY_READ="$tmp/reader.so"
c++ -O3 -std=c++17 -fPIC -shared snap/review/read_trajectory.cpp -o "$SNAP_TRAJECTORY_READ"
python -B -m unittest snap.review.test_read_criteria
python -B -m snap.review.read_proposals "$tmp/banks.gz" | cmp - snap/review/read_proposals.json
python -B -m snap.review.read_criteria "$tmp/banks.gz" | cmp - snap/review/read_criteria.json
python -B -m snap.review.read_deploy choose plain cover local active rival | cmp - snap/review/read_choose.json
python -B -m snap.review.read_deploy project plain cover local active rival | cmp - snap/review/read_project.json
```

The temporary bank file contains only recovered candidate descriptions,
prefix keys and tape identifiers. The second check binds its contents to
the digest of the first. Keep this file outside the evidence tree.

## What matched

* The prior trajectory audit now extends to all 400 Consensus fits.
  It includes 240 divider stops and 10,485,760 sampled geometries.
  All 10,604 retained candidates and their 32,575,488 fresh predictions
  match the original reach receipts after the paid polarity decisions.
* The score reader solves the regularized linear systems from the
  supplied moments, verifies the model and checkpoint links, rebuilds
  the 110 features on the public synthetic paths and reconstructs every
  score byte and 137,852 candidate utilities across the 13 arms including
  repeats. The first maximal utility recovers each Choose release.
* Project starts agree under the credit and divider restrictions.
  Free starts from the unrestricted paired choice. For all 960 nonempty
  search logs the reader recalibrates the accepted rows and starts,
  verifies all 17,499 logged payoffs to absolute error below 1e−8,
  checks declared profile arithmetic and applies the tie rule to
  the terminal rows and unchanged option. Every selected geometry,
  color and credit matches. This checks the choice given the logged
  paths. Rejected alternatives and exact site proposals are outside
  this reader. Novel means different from every original retained
  specification, even if behavior agrees on a particular test.
* The independent [execution checks](read.md) cover all 5,200 released
  programs and 7,800 grades. They include frozen 16 releases at both
  deadlines and newly selected 32 releases. The checks found 20 head
  ties and no reported cap misses. Peak fit plus head cost was at most
  0.411 CPU seconds and 64,788 KiB. The largest charged graph had 7,411
  operations. The repeats preserve the decision logs and graph bytes.
  The measurements remain historical. This check cannot verify actual
  elapsed time or process isolation.

## Does the deployed credit matter?

The table pools 40 Capture observations per cell across the same eight
groups and five buyers. It uses the fresh fit at each deadline. Memory
counts require differing immediate outputs for at least two reachable
states under one common next input. Traversing the transition graph from
reset is sufficient since any two differing output rows cannot both equal
the reset row. The counts below equal the count of positive credits.

| Method | Memory at 16 | Mean Q at 16 | Memory at 32 | Mean Q at 32 |
|---|---:|---:|---:|---:|
| Paired | 8 | .86637 | 24 | .92772 |
| Protected | 31 | .88842 | 36 | .93527 |
| Free | 33 | .87720 | 35 | .92649 |
| Vote | 31 | .89919 | 36 | .94491 |

Against the shared Consensus decision, Paired removes memory in 23 of
the 40 Capture fits at 16. Both omit it in nine. Free adds credit on six
and removes it on four. At the same sites and colors, suppressing the
final chosen credit and refitting polarity loses 866, 2,902, 1,496 and
3,708 correct bits respectively out of 122,880 at that deadline.
The refit never changed the head in these contrasts. This is a
diagnostic using the released geometry. It leaves the contribution of
the original search to that geometry unresolved.

A retained delayed cell can be behaviorally inert. The Project
shuffle control has positive credit on 31 and 36 Capture fits, yet
only 17 and 19 of those respectively exhibit any clean history
dependence. On that arm a refit changes polarity once at 16 and twice
at 32. The zero-credit diagnostic also changes how the initial home
state is treated on the very first point.

The changed-law summaries include raw hits, cases better or worse than
Consensus, credit retained or changed, counts of functionally stateful
graphs and the hit changes under suppression with original and refitted
polarity. Project includes the novelty counts. The reports exclude
identity repeats from these summaries. The full deployment receipts
retain repeats and controls. The groups are shared across schedules,
so the 40 observations do not provide 40 independent replicates.
Training returns and the validity of the practice stream itself are
outside this check. This is a development audit only.
