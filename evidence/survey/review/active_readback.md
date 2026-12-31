# Path-value acquisition and release readback

Use the project Python from the evidence root with the survey dependencies
and the regenerated `survey.train` snapshots. The checks run in one thread.
The first and last three schedules are independent shards.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/work/.cache/survey-deps:$PWD"
python -B -m unittest survey.review.test_active_readback
for block in early later
do
  if [ "$block" = early ]
  then set -- delayed short blindpath
  else set -- miscredit spread dissent
  fi
  python -B -m survey.review.read_investigate --weights work/.cache/survey/learn --buyers "$@" | cmp - "survey/review/${block}_orders.json"
  python -B -m survey.review.read_active --weights work/.cache/survey/learn --buyers "$@" | cmp - "survey/review/${block}_deploy.json"
done
python -B -m survey.review.active_effects | cmp - survey/review/active_effects.json
```

## Decisions

The reader starts each call from earlier signed replies, regenerates
the commissioning and contrast branches, assigns each candidate
a start by walking backward from the contact, and checks all 256
offers per menu. It rebuilds comparison components, active signs,
checkpoint confidences, coverage, disagreement, feature vectors, network
values, first maxima, forecasts and pre-reply locks. It uses the
declared NumPy streams and SciPy's one-dimensional averaging pass for
floating-point seals. At every 16-order prefix it also compares the
box statistics with direct wrapped sums. The frozen policy weights
are inputs and checked against their training history digests.

All 240 tapes and zero-action replays match, or 7,680 orders and
115,200 actions. The checks cover all 1,718,272 offers. Spread used the same orders across cases and groups.
Blindpath used identical orders and pre-reply metadata across all five
laws within each group. Its model uses twelve geometric features.
The other four policies made 20 explicit contrast purchases each.
Each logged 5,328 forecast values on committed paths. Miscredit hit
4,317 compared with Delayed's 4,022. Such scores depend on the policy's
own selection. In group 452402 Miscredit visited 39 distinct sites
by 16 and 67 by 32, counting calibration. The acquisition receipts
list distinct sites, feasible laws and remaining free signs per group,
in that order.

## Deployments

The release check applies the earlier independent readers to each
new history. It checks the plain and library fits, posterior and Phase
controls, marginal and projected comparisons, frozen and fresh learned
graphs, comparison revisions, views of the same order tape, D01 charges,
responses and grades. Fields are a supplementary check of plain programs
and add no independent releases. Per-stage hashes cover the detailed
readbacks across 14,400 eligible programs and 21,840 grades. The new histories reuse the same 40 goal sets. Prior
limits on recorded optimizer orientations, native posterior samples,
training evidence, process isolation and timing still apply.

## Paired effects

The aggregate reads each of the 40,040 endpoint records from all eleven
schedules and checks its tape identity and frozen response parity. It
compares the same Direct arm across schedules and against the highest
aggregate of the four specified posterior outputs on each schedule,
keeping ties. It includes each posterior comparison against Delayed
Direct by group and all Direct group hit counts. It does not choose winners separately by group. The
reported 32 rows in `active_effects.json` are fresh constructions. The
original 16 program with a new sign fit retains its original answers.

At 16 on eight Lag maps, Delayed Direct has 20,578 hits compared with
20,688 for Short and 21,557 for Rival. The corresponding Run counts
are 19,615, 19,854 and 21,111. The highest aggregate posterior
comparison in these schedules uses Rival orders with the integer
projection at 16 (21,621 Lag, 21,350 Run) and marginal calibration
at cold 32 (24,320 and 24,427). All denominators are 24,576. Fixed
within-schedule comparisons alone number 122,925. Adding cross-schedule
pairs for identical arms gives a further 25,025. The original 100,000
family cannot encompass this exploratory enumeration.
