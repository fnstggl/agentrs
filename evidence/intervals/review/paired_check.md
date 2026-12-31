# Replaying paired substitutions and their deployment

The [reader](paired_check.py) takes the acquisition and paired measurements as its first argument and the local snapshot directory as its second. Missing weights or unexpected source keys stop verification. From the evidence directory, the following runs in fresh temporary directories using the published records.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA=$(mktemp -d)
WEIGHTS=$(mktemp -d)
python -B -m intervals.archive unpack "$DATA"
python -B -m intervals.paired_archive unpack practice "$DATA"
python -B -m intervals.paired_archive unpack choices "$DATA"
ln -s "$DATA/lessons" "$WEIGHTS/lessons"
for mode in live shuffled blind separate
do
    python -B -m intervals.learn "$WEIGHTS" "$mode"
done
python -B -m intervals.review.paired_check "$DATA" "$WEIGHTS" | cmp - intervals/review/paired_check.json
python -B -m unittest intervals.review.test_paired_check
```

With the original complete local directory use it for both arguments. The replay requires the same numerical runtime to reproduce binary score digests. Timing brackets and memory receipts are checked for scope and finite values. Their magnitudes are excluded from the [result](paired_check.json).

## Scope of the reconstruction

The [proposal reader](pair_path_check.py) receives each chronological prefix separately. It uses the earlier independent [slates](slates.py) computation to rebuild the parent and compare the entire local search record. It prices both signs for all 3,075 alternatives at each of four sites, preserves the earliest minimum, and excludes all measured aliases of the incumbent when constructing the 16-option lists. It checks the twelve best distinct traces, four sampled remaining traces, permutations and stable order. Marginal costs use the independent signed losses. Additive predictions use the two separate unsigned executions less the original, followed by a new sign fit.

All seven learned paths use the saved checkpoint tensors with independently applied linear layers, SiLU and masks. The feature extractor is shared with production. Neural replay verifies the digest of every input slate, every score vector and every nomination. Training and the full mathematical validation of the features are separate reviews. No joint scores or fresh responses enter nomination.

After nomination the reader prices all 1,536 joint programs per eligible prefix. Each restricted choice reads the exact corresponding 48 prices in site-pair and row-major order. It compares the recorded signed arrays by digest, first minima, importance of individual members, opportunity counts and selected graph metadata. A tie against the common fallback keeps that fallback. Costs, proposals, assignments and serialized identities match the lock and the restart receipt.

For deployment the [pilot reader](pilot_check.py) reconstructs schedules, responses, programs and fresh thirteen-tick logs. The common graph builder supplies bytes. An independent integer interpreter and interval sums must agree on every executed tick. For each prefix the signed fit is recomputed from the eligible observations. The earlier graph also runs with its sign refitted at 32. All full traces, hit counts, terminal hits, exact trajectories, absolute errors, signed losses, hashes and commitments are checked. Stored commitments do not establish historical execution order or process isolation.

## Finite observations

All 240 cases and 480 prefixes were included. The 331 exact-fit prefixes retain the parent in every arm. The other 149 supplied 1,832,700 single prices and 228,864 joint prices, each with both sign costs. There were 318 strict improvements over the common fallback among those joint slots. The ten restricted rules scored 2,288,640 slots and nominated 71,520, counting repeats across rules. The reader checked 9,360 deployments. No frozen graph changed its sign at 32. The tests also compare 3,276 aggregate fields against the [paired report](../paired_report.json) and check the sixteen active group benefit vectors.

The primary denominator includes all 32 active structural cases at 16, six of which already fit. Full enumeration reduced aggregate paid loss by 310 beyond the single move. The final learned rule recovered 263 of that amount and the additive rule recovered 281. The learned rule selected nine joint changes. In eight of them neither member alone strictly improved the parent. Across 4,096 fresh terminal answers, the learned rule hit 1,627, the additive rule 1,624, separate scoring 1,629 and exhaustive search 1,635. These are paired diagnostics on one exposed source and one training history.

The receipt indexes scores by buyer, class or combined controls, and construction deadline. The first grade uses that deadline. The later fields always use 32 observations, so for freshly constructed 32-graphs these fields repeat the same grade. The gain is signed single loss less arm loss. The group vectors use the common arm order, including no edits. Counts of distinct executions are summed within cases and include each reference graph.
