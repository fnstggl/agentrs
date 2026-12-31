# Retention on the arbitration service

All 1,400 deadlines were eligible. Retain, Cache and Reset deployed
identical bytes at every demand. Statistics and Fresh did likewise.
On every method the final call alone matched the final decision in
the four-call sequence. The 10% service saving fails on these data.

| Method | Sequence CPU s | Final-only CPU s | Peak retained sequence payload B |
|---|---:|---:|---:|
| Retain | 26.050 | 15.822 | 1,208 |
| Cache | 26.448 | 15.560 | 19,941 |
| Reset | 27.150 | 15.934 | 0 |
| Fresh | 25.142 | 14.322 | 0 |
| Statistics | 25.739 | 14.793 | 60,024 |
| Projection | 25.524 | 11.463 | 0 |
| Score | 0.316 | 0.082 | 0 |

Retain saved 1.51% against Cache and 4.05% against Reset in the
sequence. It was faster than Cache in three of eight paired groups,
reaching 10% in one group. Cache made all 120 expected hits.
Both used 320 ballot stages compared with 600 for Reset. The three
methods used exactly the same 660,880,160 ranker replays of paid
words and 489,646,080 synthetic decisions in the sequence. These are
internal candidate simulations. The actual acquisitions across 40
histories cost 1,280 words, 14,080 actions, 4.268 CPU seconds and
2.039 CPU seconds for acquisition setup. Separate grading took
8.198 CPU seconds.

Against Fresh the mean Q of Retain differed by less than .001 at
each demand. Two individual requests lost more than .005. Both were
Appeal at 16, by .01727 on 375501 and .01805 on 375505. At 32, all
methods except the conventional ratio ranking have mean Q above .96,
but Retain's changed-case means were .94268 Leader and .92029 Appeal.
The equal programs for Cache and Reset suffice to evaluate the
timing requirement under any of these quality interpretations.

The operative comparison is between Retain and the generic prefix
cache. They start the next edit from the same surviving slots. Cache
indexes those slots and serialized stage statistics by the bytes of
the paid prefix. It stores digests of the other edited ballots, not
a copy of every edited array or the ranked program. This suffices for
the strictly increasing calls in this experiment. A single final call
still probes earlier keys but can skip cache writes. Retain records
its final survivors even on one call. The reported persistent bytes
count this payload, including four-byte rank entries. Dictionary,
array-object and interpreter overhead, public inputs and fixed weights
are outside this number. Historical process peak memory is separate.

## Checks

* The receipt covers each paid prefix on all 40 Two histories. The
  earlier pilot reader reproduces host replies and purchases, and this
  check enforces the pre-reply commitments, chosen utility maxima and
  submitted words. See [the action check](value_action_review.md) for
  independent acquisition forecasts, [the practice check](value_check.md)
  for the acquisition prior cost and [the history check](smooth_review.md)
  for the proposal prior. Training is outside the service durations.
* The learned path uses the earlier independent integer trajectory
  reader, frozen Both parameters and PyTorch floating kernels. For
  Statistics the reviewer adds per-policy fractional word occupancies
  once and accumulates unnormalized likelihood products as integers.
  At the requested deadlines this must give the same float32 channels
  as full pooled evaluation. Stored neural digests, all 13 insertion
  slots, edits, work, survivor order and collapse decisions are checked
  through the independent all-rank search. Identical deterministic
  subproblems may share a verification result. The measured methods
  are charged every actual recorded stage.
* The bridge admits service lengths 4, 8, 16 and 32. It invokes the
  registered conventional population generator only for latent rank
  samples and workload. The earlier independent projection reader
  reconstructs sensor likelihoods, synthetic occupancy and forecast
  distances, including the projected conventional choice and conditional
  center. The conventional search for that point is supplied. The
  learned candidate scores and first-minimum decisions are checked
  separately for both retained and fresh proposals on all prefixes.
* The serialized program must implement the selected ballots across
  every one-step state. The independent interpreter runs actual paid
  and goal streams. Calibration and all four quality fields use exact
  integer or rational arithmetic. Setup is charged once per service.
  The same learned setup includes the full model table for every learned
  method. Projection uses ordinary library setup. The ratio ranking
  needs no native loading. Group comparisons allocate one eighth of
  the setup to each group and use matched cases. These are descriptive
  checks on a single timing run. No projected search optimality, clock
  authenticity, process isolation or causal timing effect is established.

All 160 prefix samples yielded 61,440 latent draws. Candidate scoring
checked 4,602 values and 320 learned nominations before exploiting
identical records. Maximum loss discrepancy was below 4e-14. Two
decisions required a near-tie check and the exact rational ordering
agreed with the chosen programs. All 200 incremental evidence checks
agreed with direct pooled evaluation. All 366 distinct programs and
4,300,800 forecast positions passed. Maximum head and grade discrepancies
were below 1e-14.

## Reproduction

From the evidence root with the archived service, prior, Two tapes and
goal records, run

```sh
mkdir -p work/.cache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export COUNCIL_SAMPLES_LIB="$PWD/work/.cache/council_service_bridge.so"
export COUNCIL_INSERT_CHECK_LIB="$PWD/work/.cache/council_insert_check.so"
g++ -std=c++17 -O3 -ffp-contract=off -Icouncil -fPIC -shared council/review/service_bridge.cpp -o "$COUNCIL_SAMPLES_LIB"
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared council/review/insert_check.cpp -o "$COUNCIL_INSERT_CHECK_LIB"
python -B -m unittest council.review.test_service_read
python -B -m council.review.service_read
```

The final command prints service_read.json. Tests include split-batch
occupancy, malformed survivors, altered action and deployment records
and the allocation of setup costs.
