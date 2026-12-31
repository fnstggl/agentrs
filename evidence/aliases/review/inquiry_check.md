# Independent context choice replay

Run from the evidence directory using the experiment's CPU versions of NumPy and PyTorch. Supply the model directory from the recorded training run or a separate rerun of `aliases.train true 3000`, `aliases.credit` and `aliases.prefer` on the public practice tapes in a clean working copy. Training writes receipts with local timing, so keep the original public receipts for verification. The reader requires the final true writer, four final scorers and the training feature array. It checks weight bytes against the public hashes and reconstructs centering and scaling. Missing files fail.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export ALIAS_AUDIT_LIB="$(mktemp -d)/inquiry.so"
g++ -O3 -std=c++17 -march=native -shared -fPIC aliases/review/inquiry_tables.cpp -o "$ALIAS_AUDIT_LIB"
models=work/.cache/aliases/models
python -m unittest aliases.review.test_inquiry_check
python -m aliases.review.inquiry_check "$models" >/tmp/inquiry_check.json
cmp /tmp/inquiry_check.json aliases/review/inquiry_check.json
python -m aliases.review.inquiry_probability "$models" /tmp/inquiry_check.json >/tmp/inquiry_probability.json
cmp /tmp/inquiry_probability.json aliases/review/inquiry_probability.json
```

The C++ helper includes the existing independent pool audit interpreter. It precomputes a bit per mask and assignment, with one table of about 609 MiB. Each observed answer moves assignments from the bucket for e errors to the bucket for e+1 errors if wrong under ordinary orientation. The opposite display then has n−e errors. Ordinary and reverse weights are 15^(n−e) and 15^e. Include prior multiplicities 2N for Keep with its display variant, N for Clear and one per assignment for each change. Intersections count exact conditional splits. Stable within-bucket ranks recover late random draws without sorting all assignments. Tests compare this representation to the separate dense mistake counter and use a one-step likelihood ratio to test exact splits.

The checker reads purchases as given. All five buyers must match the earlier pooled tape through six observations, including opening commitments and common search diagnostics. This comparison does not repeat selection on those six. It then recomputes each choice before consuming that row's reply. Setup identifiers only join records. The checker uses no goals, host or production inference functions. It verifies the action, ordered menu, prefixes, paid prices, posterior masses after each observation and the four recorded work counters. The counters exclude shared opening search and mask precomputation and do not fully charge inference or express elapsed time.

At 7–16 the checker recomputes signed evidence, both conditional branches of the 79-term writer and the quantized proposals. It uses functional CPU layers with the same kernels, four frozen scorer states and first maximum ties. All learned merit vectors and exact split mass vectors must match their commitments. The split buyer also records hypothetical writer states. Reverse probes for provisional Subscribe have no trigger effect. Both hypothetical source updates are diagnostics in this case. The writer assumes independent activations even for repeated context masks. Its modal dynamic role may have much less mass than an unchanged control. In the receipt, `orientation_vs_joint_mode` counts steps where a control has greater mass than either change, irrespective of orientation. The blind scorer observes only mask size after normalization. Its actions still use the common posterior direction policy.

At 17–32 the 514 offers share a sample of 1,024 signed worlds. The checker reproduces the NumPy randomness after mask selection, verifies the entire sample hash and simulates every action. A late flat row has unanimous votes on every offered action. All such ties still consume one reading.

### Interpreting probabilities

The companion diagnostic uses the exact ratio of consecutive mass sums. For a reported bit, the ratio is one plus 14 times the previous posterior probability of that clean bit. In particular, the exact split probability is checked again using the update alone. The split field and late vote fraction forecast the clean display. For scoring against noisy replies convert either probability p to (1+14p)/16. Learned conditional forecasts already include this channel, with selected polarity and a fixed baseline for a reverse Subscribe probe. The stored writer probability itself is unsigned.

The probability receipt reports Brier means on the selected noisy purchases for each buyer's stated forecast and for the full model posterior, plus mean absolute distance between those two probabilities. Counts of copy occurrences include those with zero influence across all ten overlapping prefixes. These figures describe the policies' own purchases. They cannot rank strategies on common targets. They also cannot verify historical timing, unlogged side channels, hidden labels, true world randomness, training procedures, isolated execution or downstream deployment scores.
