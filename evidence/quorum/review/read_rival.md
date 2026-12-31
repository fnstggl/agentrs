# Rival buyer and full Challenge grade readback

Use the same version of [the deployment reader](read_deploy.md) and
[single-row check](read_row.md). From the evidence root run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=$(mktemp -d)
export QUORUM_ROW_CHECK=$d/librowcheck.so
c++ -std=c++17 -O3 -fPIC -shared quorum/review/row_check.cpp -o "$QUORUM_ROW_CHECK"
python -B -m quorum.review.read_tape rival | cmp - quorum/review/read_rival.json
python -B -m quorum.review.read_row rival | cmp - quorum/review/read_rival_row.json
python -B -m quorum.review.read_deploy base rival | cmp - quorum/review/read_rival_base.json
python -B -m quorum.review.read_search rival | cmp - quorum/review/read_rival_search.json
python -B -m quorum.review.read_deploy challenge plain balanced sparse code active rival | cmp - quorum/review/read_challenge.json
```

Rechecked 40 Rival transcripts, 520 Base releases with 800 grades, and
all six Challenge schedules, 480 releases with 720 grades. No cap misses
or harmed controls. The additional two-group Base search sample on Rival
matched the proposal hashes and selected minimum and sweep decisions. Rival
buyer choices and the Challenge solver's internal counts and nominations
are supplied here. The checks cover paid tapes, legal structures, execution,
outputs, billing and head decisions, including independent frozen refits.

The biggest recorded Challenge fit plus head cost was 2.380 CPU seconds.
Peak reported memory was 201,328 KiB. The name compatible does not imply
a guaranteed exact fit. In Plain, group 1061200 Lag at 16 has a recorded
incomplete search and three wrong paid bits. On all schedules, every
Challenge grade retained the actual display orientation. Base on Rival
had 29 wrong orientations, one tie and seven refit changes, all consistent
with Hamming calibration.

On the Rival tapes Relay is perfect throughout. Lag at 16 and frozen
32 has 24,409 of 24,576 correct bits. Fresh 32 has 24,465. The selected
incorrect decisions are individually verified single-row alternatives.

| Group | Site | True row | Released row | Through paid order | Wrong goal bits |
|---|---:|---|---|---:|---:|
| 1061201 | 6 | 0,4,3 | 0,3,11 | 16 | 56 |
| 1061205 | 3 | 1,6,11 | 1,6,9 | 32 | 111 |

The remaining 32-order alternative agrees on every paid reply. Each
single-row replacement holds all other rows fixed. None remain for
Once or Relay at either deadline in these eight groups. A separate
joint count is necessary for a uniqueness claim. All observations are
internal development checks. They carry no independent approval.
