# A conventional mixed-preset challenge

Run `alt.solve(x,y)` on a paid 16- or 32-order prefix. It returns one legal point estimate and a JSON receipt. The receipt includes `minimum` and `medoid` alternatives. All three outputs are identical for an instantaneous fit, including the identity. One search supplies all three nominations. The inputs contain only the public six-command orders and their six scalar readings. There is no dependence on training or a device index.

## Method

The white opening versus the first eleven black readings determines the working sign. A wrong sign is possible under the noise law. Within this orientation search minimizes the residual sum of squares after jointly fitting gain magnitude in [.85,1.15] and bias in [−2,2]. These constraints are internal to search. Deployment uses the unrestricted OLS head. All 120 instantaneous permutations compete first. The dynamic fits run when that best residual exceeds 1.75 per reading. The final law decision adds six units to the Trail objective versus Fade and favors the instantaneous choice by 42 units against the chosen dynamic law. These are heuristic penalties.

The native routine packs five sites into separate byte lanes. A changed preset only requires simulating the orders using that preset. Each law gets 24 chains and 20 cooling stages. Moves include exact conditional enumeration of 18 assignments of a pair of outputs, rate changes, rewiring, larger mutations and donor-row exchanges among high-performing chains. A few Trail chains start with the best Fade rows. The next stage alternates updates within chains and exchanges across temperatures. It includes swaps of both entire models and individual preset rows or older maps. It runs 192 rounds at 16 and 84 at 32. The two coolest chains contribute 256 or 112 snapshots after burn-in.

The minimum is the best visited search point for the selected law. The medoid compares forecast agreement with that law's snapshots using 48 synthetic 14-step contexts and the minimum as an additional option. The projection uses two sweeps of local changes to the medoid. A quarter-unit grid approximates expected clipped absolute-error utility with linear interpolation. Each point uses its own empirical OLS calibration. The projection excludes proposals losing more than 90 residual units to the minimum. Snapshots with excess residual over 50 are exponentially downweighted. Duplicate visits remain. The samples are correlated and the procedure uses both point-fitted nuisance parameters and heuristic stages. It supplies no exact posterior or mixing guarantee.

The receipt counts paid-order simulations and search evaluations, including screening and reconstruction evaluations. Total evaluations also include the projected trial count. Synthetic prediction work is separate in `context_ticks`. `accepted` counts installations, including initializations, refreshes and repeated choices. Exchange attempts and successful exchanges count both types. The three reported losses refer to the minimum, medoid and projected output, respectively. Unrun dynamic laws have zero in their search diagnostic when the static test stops. The native entry rejects nonfinite or extreme readings beyond absolute 10^8. The proposal stream is fixed. Numerical ties can change across compiler or floating-point configurations.

## Synthetic check

Six disjoint installations use independent uniform discretionary commands, paired noise and fresh 12- and 16-step jobs. Each fit was scored at its own deadline. As a reference, the check calls the supplied native 14-chain Pool and reproduces its adjusted minimum. It omits the other Pool nominations, specialized schedules and D01 execution. No study data were read. These are examples from the algorithm author's own testing.

| Law / prefix | Pool minimum | Alt minimum | Alt medoid | Alt projection |
|---|---:|---:|---:|---:|
| Fade 16 | .87030 | .90607 | .93571 | .93677 |
| Trail 16 | .84531 | .85280 | .84648 | .84710 |
| Fade 32 | .99142 | .99142 | .99142 | .99142 |
| Trail 32 | .99150 | .99150 | .99150 | .99150 |

The 16-order Trail projection lost to the Pool minimum in three of six installations. Equal means at 32 on these fixtures support checking saturation in the pilot. They do not establish universal recovery. Alt uses more search effort. Peak standalone Alt fit was 1.166 CPU seconds. The whole synthetic check used 22.94 CPU seconds and 30,472 KiB peak, excluding compilation and independent deployment.

## Reproduce

From the evidence directory with the ordinary Pool library built, use a single numerical thread.

    g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC afterglow/review/alt.cpp -o work/.cache/afterglow/alt.so
    python -B -m unittest afterglow.review.test_alt
    python -B -m afterglow.review.alt_check

`AFTERGLOW_ALT_LIB` and `AFTERGLOW_POOL_LIB` override the shared library paths. Tests compare packed and independent board evaluation on 80 synthetic cases, verify static nominations, replay a dynamic fit including its costs, check constrained losses and reject malformed tapes. The same tests also passed under `-O1 -fsanitize=undefined -fno-sanitize-recover=undefined` in place of the optimized build options.
