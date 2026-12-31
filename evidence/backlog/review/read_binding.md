# Revised load selection readback

This check uses the independent prefix and signed-row reader in read_practice.py and read_queue.cpp. It imports no original run, estimator or evaluation modules. The practice inputs are the same paid experiences as in that review. The earlier selection readback supplies the verified routing and control decisions.

## Evidence and updates

The reader reproduces the first observations, candidate seals and the signed one-type evidence for each two-slot proposal. At each nonzero type, substitute each of the four allowed values into the forecast equation for rows with nonzero coefficient. Normalize the resulting likelihoods with the anchor restricted to magnitude two. This is a conditional calculation holding other estimates fixed. For orders involving a single type, the factors separate under a given routing. Mixed orders retain other fitted gains as plug-in values.

Before reading the extra words, seal the three current models' continuous proposals. Rebuild every row of the later design before its own feedback, check pre-update log scores and only then compute training updates. The sign-reflected feature path shares the same parameters. For normalized output h the derivative with respect to the difference of the two unscaled hidden scores is 1−h² after doubling the output. The reader contracts this derivative with each signed response row, forms the three gradients and independently replays Adam. It compares parameter commitments and complete optimizer digests. Directional checks use an alternate calculation of the loss, and tests perturb future outcomes and a conditional mass.

All 800 blocks, 6,240,000 type records, 46,080,000 forecast rows and 9,600 updates matched. Local cache comparison also matched all saved states and per-block records. Regeneration replays 36,377,600 previously billed moves, adding zero new purchases. The repeated control reuses the first block for updates. Exchange permutes the entire later design and its replies together relative to prefix features. Its permutations retain 782 of 80,000 rows at their original positions.

The last 1,000 examples per history yield pre-update relative log scores of .013894 live, .013636 repeated, .012706 conditional mean, .007640 median and .000902 exchanged. These are practice comparisons on two-slot environments. They use continuous coefficients, a log score and all proposals. They are insufficient to determine performance after discrete release.

## Candidate and release checks

All 400 test prefixes, 7,200 proposals, 93,600 conditional type distributions and 3,200 releases were checked. Of the 400, 240 prefixes contain only single-type orders. A separate direct integer product calculation checked all four likelihood weights per type. The largest absolute normalized discrepancy was below 5e−15. No conditional mean changed rounding. The median convention gives zero when the conditional mean is essentially zero. All 344 such outputs satisfied the actual median inequality. That convention does not ensure this for every possible distribution.

The original control admission leaves 201 queue-graph releases per policy, including every Hold and Undo prefix and 41 memoryless prefixes. Relative to initial conditional means, the trained binder changed 154 of the 160 Hold and Undo graphs. This counts changes in released bytes. The full set of continuous digests, 748,800 nonzero-address weight entries, selected graph specifications and canonical bytes reproduced. This review does not grade their performance, check recipients or establish historical process isolation.

## Replay

Run from the evidence root with the original single-thread NumPy setup. For the local checkpoint comparison add `--cache work/.cache/backlog/rebind`. Timing is sent to stderr. The cache-inclusive reconstruction took 42.34 CPU seconds for training and 7.61 for selection. The likelihood and neural calculations retain the documented floating conventions for exact replay. Numerical libraries on other platforms can differ at low bits.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC backlog/review/read_binding.cpp -o /tmp/rebind_numeric.so
BIND_READ=/tmp/rebind_numeric.so python -B -m unittest backlog.review.test_read_binding
python -B -m backlog.review.read_binding /tmp/rebind_numeric.so | cmp - backlog/review/read_binding.json
```
