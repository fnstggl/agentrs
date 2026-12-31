# Recipient choice and vote readback

I recovered the packet from the sender's released anchor group. For each recipient I reconstructed the binding, the common 15 observations and the independent goals using the earlier receiver reader. I checked all three networks against their practice fingerprints and ran independent CPU forward passes from the paid prefix, including the previous relation network. The five adaptive choices, fixed control, forecasts, hashes, and actual last bills matched on all 80 receiver records. All alternatives reuse the same last noise offset.

The 480 resulting histories had 295 distinct within-recipient actions. I reran the Guide exchange search once per distinct history using the independent kernel. All candidate bytes, paid costs, measured work and ranks matched. For each of 960 releases I independently reconstructed weights, rewards, deduplication, projection, graph semantics, price and held grades. Deletion reproduced cold and restoration reproduced intact. The 80 additional union cases matched by taking the two existing ordered banks as inputs, recomputing paid errors, collapsing duplicates, and redoing projection and grading. There were 14,976 union entries before deduplication and 10,126 after. This procedure checks the post hoc pool of banks from the original transfer study. The new buyer can choose a different last order.

## Interpretation

The blind path still knows which links were tested and which slots were sent. Its numerical input paths from scores and answers are zero. The forecast sign and magnitude can use the existing observations and relation prior on all paths. Tested links remain legal. The learned buyer repeated a previously tested slot 29 times in 80 cases. Learned and Empty chose identical words in 66 cases. Among the 32 grouped cases, 11 repeated a tested slot and 18 selected the same last word as Empty. The receiver's comparison weights use the first 15 orders. Its 16th reply enters the new bank and paid errors. A packet can change weights outside its member set because the model sees counts of tested, positive and negative slots inside and outside that set. This happened in all 32 cases with packets. Eleven votes changed the actual selected program and quality relative to Cold.

| Case | Cold | Intact | Wrong | Union |
|---|---:|---:|---:|---:|
| Issue aligned | .81543 | .80847 | .81122 | .81793 |
| Extend aligned | .72577 | .72241 | .71912 | .73090 |
| Issue misleading | .82043 | .81750 | .82043 | .82086 |
| Extend misleading | .71088 | .71362 | .70490 | .71613 |

The table reports mean Q. Intact trails union in all four cells. One misleading Issue case loses more than .02 relative to Cold. Each cell has eight groups. Schedules, laws, alternative questions and donor conditions reuse histories. This readback makes no simultaneous confidence claim. In the receipt Cold uses the learned buyer with an unweighted vote. Empty, Blind, Shuffle, Uncertain and Fixed use their corresponding buyers followed by the same cold procedure. Shuffled is a vote using the learned buyer. Each effects triple gives counts of strict gains, losses, and losses over .02 for the left arm.

## Reproduction

Run from the evidence directory with the local original or matching regenerated snapshots in `work/.cache/fares/prior`. Use `--prior DIRECTORY` to redirect. Regeneration in a separate scratch copy uses `python -B -m fares.train 0 1 2 3 4 5 6 7` and then `python -B -m fares.tutor 0 1 2 3 4 5 6 7` with prior, choices cache and final learn and choices traces initially absent. Retain original evidence for comparison. Both snapshot readers use CPU and `weights_only=True`. The executable fails when a required checkpoint is absent.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=fares/review
td=$(mktemp -d)
export FARES_READ_LIB="$td/check.so"
c++ -O3 -std=c++17 -fPIC -shared "$d/read_guided.cpp" -o "$FARES_READ_LIB"
python -B -m unittest fares.review.test_read_end
python -B -m fares.review.read_end | cmp - "$d/read_end.json"
```

## Accounting and limits

All grades matched recorded eligibility. Each buyer price includes the original full 16-order acquisition, the joint planning time, and one new reply. Thus its CPU figure also includes the original final order, although the new program uses just 16 observations. The replay price is separate. The new scores share Guide banks across votes on a common buyer. The receipt counts 480 bank calls and their full 51,314,688 trial slots, with the deduplicated replay counters reported separately. Per-arm body time must cover generation, binding and voting. Union time must cover both inputs. The archived totals include additional release costs without independent breakdown. Sender costs are counted once per source, and independent fit sums count the shared generation anew for each arm. These are separate views and should not be added.

Selection is reproducible with only the paid prefix, fixed schedule, packet, binding and specified snapshots. The original fixed question and response existed already. Matching commitments alone cannot attest chronological isolation. The readback checks snapshot fingerprints, original storage receipts and replayed numbers. Training, process isolation and historical time remain outside this check.
