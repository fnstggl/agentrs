# Single-command information acquisition

One reset pulse order uses just one nonzero command, with any pattern of advances and pauses. The two blank openings recover the offset. All 31 nonempty patterns and 13 sensor addresses give 403 tests of each command. Exact duplicate outcome vectors over all 729 columns and three structural modes reduce to 150 tests. An idle tick can change a Dwell hold, so interior pauses are retained.

The buyer uses equal prior mass on each of the five public laws, with seven equally likely structural offsets. Given a structural law, the support of motion tables factors by command because every order probes only one command. Adaptive choices are deterministic given past observations, hence contribute no further likelihood. Multiply surviving counts across the seven columns for each structural law. A compatible fixed control contributes 7 × 729⁷ because its offset is fixed. These are arbitrary precision integer counts in the order Keep, Code, Direct, Yield, Dwell. After normalization, each structural prediction averages uniformly over surviving trit columns for the proposed command. Display probabilities include the observed shift.

At each choice the buyer maximizes predictive entropy in bits rounded to units of 10⁻¹⁰ by nearest-even rounding. Ties use the lowest command, then the first binary pulse pattern in lexicographic order, then the lowest sensor address. Previously purchased tests are excluded. Each event records the prior sizes, masses, predictive display probabilities, rank vector digest and prefix commitment before taking the reply. The 30 decisions score 31,500 cells including 31,065 eligible cells. Building the menu simulates 67,797 column trajectories of five ticks. There are 32 purchases and 256 actions including both mandatory openings. The eight separate synthetic runs used at most 0.76 CPU seconds per acquisition including the simulator on the review machine.

## Readback and limits

This is the buyer author's own audit. The reader uses another arithmetic implementation to enumerate the menu, compute posterior support, choose actions and check logged commitments. It uses the paid replies as given. Across the 40 published purchases, all 1,200 decisions and all 1,260,000 rounded score cells matched even with the second normalization order. In 64 control forecasts a binary64 component exceeded one by 2.22 × 10⁻¹⁶. That was also the maximum probability sum error. No choice changed. The checker allows 10⁻¹⁴ for that range check and 10⁻¹³ against reconstructed forecasts.

At 16 the smallest surviving structural support over 24 changed cases was 123,459,600. At 32 only three Dwell cases had one structural table left. One Yield case retained two possible laws. Counts describe possible physical tables and may include behavioral aliases. Greedy entropy here concerns the immediate reading. It gives no guarantee of optimal longer-job accuracy. The separate exact factor solver and deployment scores lie outside this check.

The synthetic receipt uses separate fixtures. The public acquisition readback runs in about two CPU seconds. Reproduce from the evidence root with one numerical thread.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest carousel.review.test_single carousel.review.test_observers
python -B -m carousel.review.check_single | cmp - carousel/review/check_single.json
python -B -m carousel.review.read_single | cmp - carousel/review/read_single.json
```
