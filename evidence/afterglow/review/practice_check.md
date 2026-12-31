# Independent readback of practice learning

From evidence, on a single numerical thread, with the cache directory available, run

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    g++ -std=c++17 -O3 -fPIC -shared afterglow/review/practice_sim.cpp -o work/.cache/afterglow/practice_read.so
    python -B -m unittest afterglow.review.test_practice_check
    python -B -m afterglow.review.practice_check | cmp - afterglow/review/practice_check.json

The optional native override is AFTERGLOW_PRACTICE_LIB. Positional history integers restrict the archive replay. The reader uses the published practice archives and the recorded experiment design, without producer imports, private weights, training lock files or target installations.

## Checks

* Redraw all eight orders, input permutation, speeds, lag choice, single-cycle links, calibration and noise. Reconstruct readings at all 48 positions of each installation with a separate integer array formulation. The opening, prefix and paired continuation are determined by the declared streams.
* Reconstruct 128 cold proposals per installation. A standalone alternating-board interpreter computes the regional sums for all start and edit candidates. Fit an intercept and slope from the first four orders. Reproduce scores and selection, then recover ordered endpoints by quotient and remainder, and change the speed or move along the cyclic list of legal older sources. The first branch exchanges two inputs, the second changes one scalar, and the joint branch changes all three.
* Recompute each of the 37 single and 119 joint features, including prospective differences. Five of the one-edit statistics are crossed with four contextual fields. The joint model concatenates the three feature blocks and eight edit or interaction fields. Verify all proposal, feature, candidate forecast and commitment digests before consuming the later recorded replies for credit. Hypothetical forecasts use later questions known at the outset. Their heads and anchor selection use only the first four replies.
* Rebuild triangular gains relative to the anchor with the original later readings and with the next installation's raw readings in each block of 100. Verify positive, negative and unchanged contributions in the full arrays. Update both ridge systems, including the shared marginal learner's two blocks of examples. Verify normal-equation residuals, sufficient-statistic and coefficient hashes, choices, realized returns and prediction errors on held practice at 0, 100, 1,000 and 10,000 scored training installations. Test the first update independently by augmenting the design with √3 times the identity and solving least squares directly.
* Recreate every saved checkpoint from the reconstructed state, event, validation and archived bill. Link by the previous digest starting from the validation tape. Compare terminal hashes and sum the recorded clock fields and maximum resident memory.

The output training and validation counts are separate. Each stop reports rows of [mean squared prediction error, selected mean utility change, non-anchor choices]. The denominator for selection is 100 held practice installations per history. The coefficient reconstruction requires matching NumPy, binary64 reductions and single-thread BLAS behavior. The independent checks cover numerical decisions and the data needed to replay them. They cannot prove wall-clock commitment order, process isolation, actual hardware prices or external validity.

## Interpretation

The opening and continuation design is known in advance. Candidate scores and feature commitments can be reproduced without future responses. The validation tape is created in advance but its returns never enter the reproduced ridge statistics. An explicit zero-initialized model chooses the anchor on every tie. Each 24-way proposal set is sampled with replacement. Duplicate proposals therefore count repeatedly in fitting and in the prediction-error denominator. Some changes fail to affect any supported residual. A different first drive also need not change the true noiseless readings during the shared five-command suffix.

The corruption exchanges raw later readings, which may come from a different question and a different calibration. It is a test of losing correspondence between predictions and readings. It does not isolate the loss of joint credit labels alone. The held-practice score is for noisy six-tick observations on single-preset examples. This readback does not certify deployment, long-horizon generalization or any scientific gate.

## Observations

All 808 batches matched, including 80,000 training and 800 separate validation installations. The total of 646,400 orders implies 9,049,600 moves and 3,878,400 noisy scalar readings. The bills summed to 110.179 CPU seconds across the eight histories and peaked at a reported 116,184 KiB. This separate readback used about 64 CPU seconds on one thread.

Of 1,920,000 scored joint training slots, 1,580,024 were distinct program proposals after collapsing identical programs separately within each installation. In 194 slots the joint program did not change the raw sums on either of the two non-opening prefix orders. In 105 of those slots neither component changed them either. In 1,807,069 slots the joint raw changes differed from the two-component sum at some paid prefix position. The paired first-drive manipulation left all five true continuation readings unchanged in 12,083 of 80,000 training installations. Joint noisy returns were positive at 588,813 slots and negative at 1,331,187.

Across histories, mean held-practice joint prediction error fell from .007661 untrained to .005957, .005426 and .005340 after 100, 1,000 and 10,000 training examples respectively. Final selected mean utility changes were .014649 learned, .014931 paid, .016239 squared-error ranking, .009177 marginal and −.048787 shuffled. The held mean anchor was .707846 and choosing by hindsight within these candidates would add .079550. The reduction in mean prediction error therefore did not translate into the highest selection utility in this check. The likelihood control orders edits by a raw squared-error reduction on a different scale, so its logged squared prediction loss has no direct calibration interpretation.
