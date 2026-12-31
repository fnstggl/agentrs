# Independent replay of random and local bindings

The [reader](proposals_check.py) takes a directory containing the buy, 16 and 32 records. Run from the evidence directory with a single CPU thread.

```sh
OPENBLAS_NUM_THREADS=1 python -B -m unittest prefill.review.test_proposals_check
OPENBLAS_NUM_THREADS=1 python -B -m prefill.review.proposals_check prefill/.cache | cmp - prefill/review/proposals_check.json
```

## Separation of selection from evaluation

The first pass reads the paid records, unpacks the diagnostic default and tests all subsets of distinct writer keys within each expression. A repeated writer uses one shared bit. It obtains the two mode-specific likelihood ratios using the stipulated independent link approximation. Reader association uses the log of a shared marginal over a product of independent marginals. The random control has zero association and zero writer proposal weight but still uses the same local evidence to rank equal paid errors.

The reader shares NumPy's random tape and floating reduction convention. It samples balanced partitions, applies each reader swap, samples every writer and repairs empty slots with current costs and capacities. The independent check names each address by a scatter minimum over reader positions. It reconstructs ordered proposal and payment digests, repeats, repairs, proposals fitting the tape, generation minima, accepted counts, the evolving per-row survivors and final choice. The first quarter is replaced unconditionally. The selected graph is the best proposal across all generations, which can differ from the final population. The supplied compiler reconstructs the selected bytes. Neither the production search nor its host is called.

Every paid trace and choice is verified before the second pass opens any grade files or generates the fresh material. A scalar recurrence and a separate vectorized terminal-slot calculation regenerate predictions, including zero writes and the prescribed line breaks. The scalar check covers the selected graphs at 16, their sign-only refits at 32, and fresh choices at 32. It checks all answers, costs, true and extra links, mode, and commitments. Candidate ceilings use only cold fits at the same budget. They refit each candidate's sign using absolute error on paid observations, retaining identity on ties.

## Reading the coverage diagnostic

The [receipt](proposals_check.json) groups structural rows by buyer, native budget, arm and true law. Rows are ordered by group number. The columns are named in the receipt. For each nonflat search the fresh hits count out of 128 is shown for the selected graph, the best exactly tied graph, the best graph attaining minimum paid loss, the best of all 2,304 proposed graphs, the best ever accepted and the best surviving in the last generation. A flat dispatch has only one proposal. Ranking uses the sign from the compulsory literal as in the search. The diagnostic also records how many candidate heads would change on refit. The `correct_links` and `max_links` columns count true positive links out of 63, independent of mode.

| Buyer | Budget | Selected | Best exact tie | Best paid fit | Best proposed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Information | 16 | 1,501 | 2,228 | 2,228 | 2,240 |
| Information | 32 | 1,837 | 2,494 | 2,515 | 2,578 |
| Cluster | 16 | 1,440 | 2,147 | 2,147 | 2,200 |
| Cluster | 32 | 2,156 | 2,772 | 2,772 | 2,786 |
| Fixed | 16 | 1,440 | 2,147 | 2,147 | 2,200 |
| Fixed | 32 | 1,863 | 2,564 | 2,585 | 2,605 |

Local search, both structural laws combined, out of 4,096 per row. In the Information 32 row, 1,518 errors remain at the best proposed graph per case. Restricting to minimum payment adds 63 errors, maximizing edge agreement adds 21 and keeping the earliest exact tie adds 657. All 192 local structural searches fitted the paid tape exactly. None of the 192 random searches did. Among all proposals the highest true-link count was 46 of 63. Only nine proposal heads changed from the literal sign, all in the random arm.

These maxima use evaluation labels in hindsight and overstate achievable selection. They depend on this particular goal sample. They are diagnostic only. No target was fed to a search. The full replay covered 884,736 proposals, 960 choices, 1,440 selected deployments and 113,246,208 counterfactual replies, taking about 46 CPU seconds. Recorded search times are read from the saved receipts. Intermediate survivor arrays were reconstructed from the proposed moves. The original records commit proposal IDs, losses and aggregate acceptance counts, without a separate hash of every surviving population. This review takes acquisition tapes as given. The reviewer also designed the fixed and cluster schedules.
