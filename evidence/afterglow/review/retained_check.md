# Retained practice replay

This check uses the original public practice receipts, their independent simulator review and the separate trajectory reviewer's numerical helpers. It has no production imports and no deployment inputs. Run from evidence on one numerical thread.

    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
    g++ -O3 -std=c++17 -shared -fPIC afterglow/review/practice_sim.cpp -o work/.cache/afterglow/practice_read.so
    g++ -O3 -std=c++17 -march=native -ffp-contract=off -shared -fPIC afterglow/review/retained_local.cpp -o work/.cache/afterglow/retained_local.so
    python -B -m unittest afterglow.review.test_retained_check
    python -B -m afterglow.review.retained_check | cmp - afterglow/review/retained_check.jsonl

The libraries can be overridden by AFTERGLOW_PRACTICE_LIB and AFTERGLOW_RETAINED_LIB. Optional `--checkpoints work/.cache/afterglow/survival` also checks the original four model locks per history. Trailing integers restrict the replay to the requested history numbers. The checks require matching NumPy, BLAS reduction order and binary64 semantics. No weights are written.

## Scope of the reconstruction

* The previous practice check covers physical draws and meter noise. Here regenerate the order designs and 128 random proposals, replay the first four paid orders and select by the first least-squares minimum. Verify the initial score, anchor and paid tape digests.
* Regenerate the four 200-proposal walks from the common opening using the independent walk reader's random stream, edit decoder, integer dynamics and likelihood helpers. In this uniform-proposal stage the priority bit cannot change the first sampled operation, but all 15 later draws still advance the stream. Score all four reset orders on each proposal. Save the active state every 25 steps directly while walking. Retain the initial state last and put the first lowest-energy path winner first. Mark only the earliest occurrence of each exact program as eligible. The tests separately decode every accepted step of one 100-case batch in Python.
* Recompute each retained energy using all 24 readings, including the two fixed openings. Verify the profile expression against direct squared error with bounded slope magnitude and .35 times the squared intercept. The corresponding forecasts use ordinary unconstrained regression on the prefix. Rebuild pairwise forecast disagreement and its averages over the unique hypotheses with uniform, 1.28 and 5.0 temperature weights.
* Rebuild the 15 features and five context products for every program relative to slot zero. Check complete trajectory, bank, energy, feature and prospective forecast digests before consuming the four later recorded answers for labels. Compute the advantage over the incumbent with triangular score. The exchange control permutes non-reference targets among the other unique programs of that installation. It leaves zero in the reference slot. Duplicate program slots are excluded from both estimation and selection.
* Accumulate the distinct programs' normal equations with two target columns. Check the ridge gradient residual at every fit. An independent augmented least-squares solve checks the first batch. At four stops reconstruct all held indices, signed differences and means with rounding to twelve decimals and first-index ties. Check the chained parent hashes, each stored parameter and statistic digest, final digest, bills and reported absence of new paid orders.

Each line of the receipt covers one history. Stop numbers count training blocks of 100. The five entries per method are mean utility change, non-reference choices, choices saved at intervals, positive outcomes and negative outcomes. The interval count includes the final temperature step. Since best visits precede these slots, an identical earlier winner is counted at its first appearance. Training and held counts are separate. `identical_labels` excludes slot zero and includes random fixed points. `only_intermediates_help` requires a positive interval advantage with no positive path-winner or starting advantage. `exact_peak_ties` counts distinct alternative rows with equal directly recomputed energies. `near_peak_ties` includes those within 1e−7.

## Limits

Raw practice answers already existed when this revision was developed. Reconstructing the forecasts from permitted inputs verifies a computational dependency. It cannot show that a previously archived answer was physically inaccessible. Shared arithmetic from two earlier independent readers is explicitly relied on. Hash and bill replay cannot establish hardware isolation, timing authenticity or performance on the longer, switching-preset deployment. The analysis uses noisy four-order returns. Even a positive advantage in hindsight need not transfer to noiseless evaluation.

Each unique candidate contributes one regression row. Inquiries with more distinct programs therefore carry more total training weight. Exchange preserves the distribution and mean advantage within each inquiry, leaving some contextual information about whether changing the incumbent tends to help. It also allows fixed points. The control tests correspondence between an alternative and a specific gain inside the same bank.

## Outcomes

All eight histories matched through their terminal receipts and the 32 local stop checkpoints. The 80,800 installations give 64,640,000 proposed steps, plus 323,200 starts. The charged search-order count is 259,852,800 internal replays across all paths, with no additional paid readings. Reported costs summed to 148.574 CPU seconds and reached 105,932 KiB peak. This independent replay took 102.787 CPU seconds.

The 80,000 training inquiries retained 1,184,101 distinct rows after within-bank deduplication. Of 1,104,101 non-reference targets, 340,873 were positive and 761,884 negative. The exchange preserved 80,974 non-reference labels exactly. The 800 held inquiries retained 11,615 distinct rows. Among 553 held cases with some positive alternative, 203 had positive options only at saved intervals outside the four winners and start.

The held mean incumbent utility was .792585. Hindsight selection could have added .038715. Mean changes for the trained rule at 100, 1,000 and 10,000 training installations were −.002358, −.000178 and +.000506. The final rule changed 336 choices, using 269 saved intervals. It improved 182 cases and harmed 150. Mean changes were +.000789 for the 1.28 medoid, +.000345 for temperature 5, −.024462 unweighted and −.000416 after exchange. Useful intermediate examples existed in hindsight. This practice replay shows little change in mean utility from learning to choose among them.
