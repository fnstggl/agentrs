# Sequential dependency audit

Read the six complete acquisition archives, the medoid parents, the original two-link releases and the sequential paths. Use only verified final sufficient statistics from the corresponding practice history. Each local checkpoint must have the public end digest, and both reconstructed single and pair ridge solutions together must match the published parameter digest. The motion table itself is supplied by the parent fit. The replay strips its law and takes only the six by seven motion entries into the decision.

For each stage a separate C++ kernel builds neighbor bit sets and simultaneous site occupancy masks. Count a cancellation or a hold when a proposed destination contains any neighbor of the corresponding type. Read the flag before the tick. Fit a fresh modal offset using the earliest maximum on each counterfactual. An independent implementation of the 39 features then checks all forecast, feature and eligible score commitments.

The 451 simulated entries include hypothetical overwrites of earlier contacts. They remain in the logged feature matrix. Only changes on unused sites can be selected, with counts 420, 312, 220, 144, 84, 40, 12 and 2 at the eight stages. The first seven stages add pairs in the original public order. The eighth chooses the last unused site’s type using a single effect. Uniform generation takes one integer from the remaining menu at each stage. All deterministic choices use the first maximum after twelve-place rounding. The cumulative selector maximizes the sum of the unrounded step predictions after rounding the cumulative total. It also allows stopping at the original table. The paid selector chooses the earliest agreement maximum.

## Findings

* All 2,880 method trajectories match, including 1,152 control bypasses. The other 1,728 paths had 13,824 stages, 6,234,624 simulated entries and 2,132,352 eligible scores. The independent serializer reconstructed all 4,800 selected program byte strings, receipts and program charges. Summed upstream, generation and emission bills showed no cap excess before final head fitting.
* The learned, identity, marginal, exchanged and paid policies reproduce the previous release by selecting the first pair only when its rounded score is positive, otherwise using the unedited table. This matched all 2,400 comparisons including bypasses. The random generator has a different stream and always proposes an edit. Its trajectory is checked directly.
* The learned start was positive on all 288 changed buyer, case and budget combinations. Every selected cumulative maximum was later than the first step. In 116 of those 288 paths the selected program had lower paid agreement than some available prefix. Of the learned full fifteen-site endpoints, 90 were exclusively cancellation links and zero were exclusively delay links. Thus allowing all link types did not suffice to reach the full delay template on these paths. This count concerns endpoints before the stopping choice.
* These rows share physical groups and budgets. The counts do not represent independent trials. The replay checks actual paths and emitted bytes, conditional on paid observations and upstream tables. It does not independently determine the acquisition policy, parent optimum, physical timing, held scores or causal effect of a selected prefix.

## Reproduce

Use the same numerical runtime as the training reconstruction. If the local training files are absent, rebuild the verified training histories first. Those files stay local. The six audit loops used 45.28 CPU seconds here, excluding compilation and testing.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# Optional regeneration after building the practice contact kernel.
python -B -m carousel.train 0 1 2 3 4 5 6 7
export SEQUENCE_MOTION="$(mktemp -d)/sequence_motion.so"
g++ -O3 -fPIC -shared -std=c++17 carousel/review/sequence_motion.cpp -o "$SEQUENCE_MOTION"
python -B -m unittest carousel.review.test_sequence_read
python -B -m carousel.review.sequence_read "$SEQUENCE_MOTION" | cmp - carousel/review/sequence_read.json
```
