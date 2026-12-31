# Pallet development readback

Run from the evidence root with the project environment. The sample uses the
same little-endian platform, NumPy generator and C++ standard library shuffle.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest pallet.review.test_read_deploy
python -B -m pallet.review.read_tape active rival bridge | cmp - pallet/review/read_adaptive.json
python -B -m pallet.review.read_deploy base plain cover gauge active rival bridge | cmp - pallet/review/read_base.json
python -B -m pallet.review.read_deploy challenge plain cover gauge active rival bridge | cmp - pallet/review/read_challenge.json
python -B -m pallet.review.read_link | cmp - pallet/review/read_link.json
build=$(mktemp -d)
export PALLET_POOL_CHECK="$build/libpoolcheck.so"
c++ -O3 -std=c++17 -fPIC -shared pallet/review/pool_check.cpp -o "$PALLET_POOL_CHECK"
python -B -m pallet.review.read_pool | cmp - pallet/review/read_pool.json
```

## Observations and grades

All six schedules cover the same eight groups and five laws. Together the
240 tapes record 61,440 moves and 46,080 readings. I checked every tape,
4,080 artifact records and 6,240 grades, including the privileged references.
The byte reader reconstructs complete programs from legal part descriptions.
Distinct graphs within each tape and stage run through the common D01 batch
interpreter. The reader compares all measured and goal trajectories to its
own mechanics, and compares selected scalar VM states. The head replay
maximizes paid hits with smallest offset breaking ties. Score reconstruction
includes every prediction byte, stratum, exact job count, fee, cap decision,
prefix seal and frozen feature digest. All unit and grade caps passed on
recorded costs. Maximum fit plus calibration was 0.509 CPU seconds rounded up.
No control lost a point. There were 195 mismatched offsets and 54 changes on
refit across all primary methods. The head can legitimately depart from the
known display shift when physical predictions are inaccurate.

Each changed-law row in the receipts sums eight paired cases with 1,792
scored placements and 128 jobs per case. A signature compares every oriented
single and every two-part overlap, placing the first part at column two.
This covers both reversals and shifts −2 through 2. A covered site gains at
least one unit, so the next support term from that site cannot decrease even
when its surcharge drops from one to zero. Earlier overwritten contacts can
therefore be left in the maximum. For each preceding part, its contribution
to a new reading is its earlier lift plus the pair's second reading. The
floor cannot dominate that contact since minimum top is three and maximum
bottom is two. Equal signatures give equal crowns and pair contributions,
hence equal readings by induction on arbitrary legal jobs. A discrepancy
already supplies a distinguishing prefix. The check compares each deployment
to the actual world and says nothing by itself about all other compatible
worlds.

On Active, Bridge and Rival, fresh 32 Minimum and Consensus match every
changed case for every input by this test. Active Minimum and Consensus
return the exact hidden description only 22 and 10 times respectively out
of 24. Their frozen programs match only eight changed cases on Active. These
are conditional results on observed groups, with shared seeds across laws
and schedules.

## Search checks and limits

For all primary decisions I checked the reported bypass, swap and candidate
volumes, first-best tie rule, both selected forward scores, conditioned losses,
synthetic hash for singleton ties, and identity replay. The separate C++
reader repeats the numerical algorithm on the prespecified first group at
both deadlines on all six schedules. It filters intervals in part coordinates,
accumulates charges and updates one row at a time. Each dependent term uses
the measured earlier support. Separate full forward rollouts replace that
support by predictions. All 2,304 retained trial rows across 60 decisions
match the recorded digests, losses, counters and synthetic votes. The reader
checks 760 Active menus and fully replays 95 decisions in that same group,
including 1,840 further visits and pairwise disagreement sums. The
`--all` option extends this sample and changes the receipt.

The challenge check covers all 960 releases. The 160 Center and 360 Bridge
fallbacks retain identical peer bytes and at least the peer's recorded fee.
All 48 Center certification claims and 16 Bridge resolution claims yield
true-world equivalent programs. I checked the algebra of reported counts,
support of chosen releases, 976 Rival forecasts and its exploration stream
and accounting. The other 304 Rival forecasts depend on conditional banks.
Bridge openings, stages, endpoint measurements and movement constraints are
checked. Internal specialized solver banks, adaptive Bridge and Rival
optimization, full random and library generation, exact attribution of
combined costs and original process isolation remain outside this check.
Observed timings and seals cannot independently prove historical duration
or commitment order. This is a development diagnostic.
