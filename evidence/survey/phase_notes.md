# Sign-moment comparison on existing histories

The protocol is [phase.md](phase.md). This additional conventional method leaves the original acquisition, orientation failures, fits and receipts intact. It uses no new purchase. The test invocation from the evidence root uses NumPy with a single CPU thread.

```
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared survey/phase.cpp -o work/.cache/survey/phase.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m unittest survey.phase_tests
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m survey.phase_tests
g++ -std=c++17 -O2 -ffp-contract=off -fsanitize=undefined -fno-sanitize-recover=all survey/phase_tail.cpp -o work/.cache/survey/check_phase
work/.cache/survey/check_phase
```

Use `survey.phase.solve(x,y)`. The new native source includes the original solver in one translation unit. It shares the exact comparison graph, field kernel, sampler and single-program projection described in [rival_notes.md](rival_notes.md). When there is just one component and one consistent comparison law, no relative phase remains to integrate. Those fits use the same random tape as the original.

## Continuous approximation

For a proposed orientation at site i let s be the observed sign, m the current Gaussian mean, C its covariance, and z equal to s times m_i divided by the square root of C_ii. Add log Φ(z) to the score, with Φ the standard normal CDF. Define a as the normal density at z divided by Φ(z). This step increases the mean by s a C[:,i] / sqrt(C_ii), and decreases covariance by a(a+z) C[:,i] C[i,:] / C_ii. Update only the unprocessed sites. These are exact moments for one truncated normal step. Projecting back to a Gaussian before the next sign loses information and makes the approximation order dependent.

To avoid products of tiny normal probabilities, accumulate scores in log space. Below −8 use the continued fraction for the inverse Mills ratio, retaining the small excess over −z separately in the covariance update. Diagonal stabilization of 1e−10 in the phase calculation is fixed. Any subsequent variance guard below 1e−12 is counted. The numerical fixture compares seven thresholds from 8 to 1,000 standard deviations against separate scaled Simpson integration. It checks absolute agreement within 1e−8 for the log probability and shift and 1e−7 for the curvature. This controls numerical representation. A stable calculation can still give a poor probability model.

## Relative signs and projection

Fix one common sign. Add whole components in descending order of proximity and size using both possible relative orientations. Three deterministic passes use nearest, farthest and mixed within-component orders. For n distinct sites keep the highest scoring B orientations after each component, with B equal to floor(700,000,000 / n³) clipped to 4 through 128. The omitted branch count is cumulative at pruning decisions. The largest local omitted probability fraction reports mass relative to the surviving calculation at that step. Neither is a bound on omitted posterior mass. For each viable law report the median of the three approximate log likelihoods. Select the higher value on ambiguous records. Average normalized orientation weights equally over the three passes for that law and project thirty stratified phase representatives to 900 retained continuous samples.

## Disjoint checks

The receipt `phase_tests.json` includes both original synthetic disconnected schedules and a separate stress input with thirty disjoint paths covering 390 sites. There was no new adaptive query. All fits reproduced the paid answers, without a numerical fallback or variance guard. Maximum fit CPU before graph export was 1.684 seconds, and peak high water was 93,164 KiB. Connected identity and display reversal tests passed. Timing may vary on replay.

On the independent schedule the Lag result at 16 decreased from 2,477 to 2,474 of 3,072, while at 32 it increased from 2,671 to 2,716. Run increased from 2,366 and 2,544 to 2,387 and 2,732. These are one synthetic map and two already specified input laws. The same-schedule result only shows that underflow can be removed with mixed predictive effects. Phase ambiguity, restricted orientation support, order-dependent Gaussian approximation and finite trajectory optimization remain.
