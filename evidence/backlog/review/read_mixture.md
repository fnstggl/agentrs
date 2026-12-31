# Reconstruction of the complete-sequence revision

This reader builds on the independent signed design, practice generator and conditional calculations in read_queue.cpp, read_binding.cpp and their Python companions. It uses the same single-thread NumPy and float64 conventions. It imports no producer, host, compiler or grading code.

## What is integrated?

For one proposed wiring and fitted gains, let B be the product of the observed probability factors relative to a fair response, each of the form (10 + y times forecast)/10. For each type k take the average ratio B(k←v)/B over its four alternative effective loads, restricting type one to ±2. Multiply B by all thirteen averages. The independent native reader uses summed log increments. The deployment cross-check uses exact integer likelihood products and rational division.

This calculation gives the complete marginal when no measured row involves two unknown coefficients at once. That condition holds at 240 of 400 deadlines, including the three single-type schedules. It is an approximation elsewhere. A test supplies a mixed-input counterexample using a two-slot Hold path with two distinct positive requests accepted, two denials and subsequent accepted zeros. Joint marginalization and multiplication of separate corrections give different answers.

## Practice

All 800 blocks regenerate from the same paid seeds. The reader verifies observations, the earlier bank, extra features, rounded conditional means, normalized log weights, initial choices, subsequent evidence, whole-word credit and all 16,000 optimizer updates. Each prior is computed before the next eight orders. A forecast at each step uses the signed state before consuming the corresponding response. The data replays cover 36,377,600 earlier moves and add zero new charges.

The log likelihood of a candidate is the sum over its 96 later responses. Weight the complete paths once with the learned distribution. The derivative of negative log likelihood with respect to the input logits is the prior distribution minus the distribution normalized again after multiplying by those path likelihoods, averaged over installations. Central differences of a direct mixture calculation check 64 directions. All stored state digests and the local byte comparisons agree. A separate resume fixture matches an uninterrupted update. The replay establishes commitment consistency, without authenticating process boundaries or past clocks.

All 80,000 pre-update live mixture scores differ from drawing a separate routing after each reset. The last 1,000 installations per history average .023721 relative log reward per request for the whole live mixture, .023367 for independent mixtures per word, .020953 for the single live choice and .020851 for maximizing integrated evidence. These are practice log scores. They do not measure fresh absolute error of deployed graphs. Random credit permutations retain 79,729 of 480,000 route positions, including 114 entire six-route rows. Blind suppresses explicit reply-derived features and the integrated evidence. The request repetition rate, fitted loads and bypass still depend on the paid history.

## Decisions

All 7,200 deployment evidence scores agree with integer products of the stated correction within 1.64e−13. No maximum ties, no changed winner under rescaling, and no initial-versus-direct winner differences were observed. The shared conditional loads, 86,400 scores, priorities, 4,800 release specifications and canonical D01 bytes agree. On 160 changed prefixes the live rule equals the integrated choice 155 times. Both select the true routing 70 times. The two-rule comparison selects it 156 times. The five differences all occur at 16. They are listed in the receipt as buyer, group, law, orders, integral index and live index. The stronger guard changes 41 memoryless admissions and leaves all changed cases alone. These checks do not grade the programs or establish generalization.

## Replay

Use the original numerical environment from the evidence root. For the additional local optimizer-state comparisons, include `--cache work/.cache/backlog/reweight`. Timing is written separately on stderr. The cache-inclusive check took 30.43 CPU seconds for practice and 8.05 for selection. Platform-level floating changes can affect byte checks.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC backlog/review/read_mixture.cpp -o /tmp/mixture_numeric.so
MIX_READ=/tmp/mixture_numeric.so python -B -m unittest backlog.review.test_read_mixture
python -B -m backlog.review.read_mixture /tmp/mixture_numeric.so | cmp - backlog/review/read_mixture.json
```
