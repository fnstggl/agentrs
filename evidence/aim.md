# Better questions did not follow from a better representation

**Reject the projected buyer.** Four questions chosen using a forecast of downstream benefit gave .01832 mean error on curved problems, compared with .01172 for maximum variance and .01883 for random choice. None of the four required paired comparisons passed. The message to the chooser mattered for behavior. Withholding it changed the sequence in all 24 curved cases, but the estimated benefit of seeing it was .00466 [−.00581, .01767] and turned negative after removing the most favorable history.

| Buyer | Straight at 12 | Straight at 32 | Curved at 12 | Curved at 32 |
|---|---:|---:|---:|---:|
| Projected | .00605 | .00508 | .01832 | .01265 |
| Fine variance | .00472 | .00390 | .01172 | .01121 |
| Coarse variance | .00455 | .00303 | .01389 | .01338 |
| Uniform random | .00449 | .00309 | .01883 | .01317 |
| Forecast substituted while asking | .00608 | .00515 | .02299 | .01062 |

Every arm began at .01759 straight and .02775 curved. On curved cases the proposed buyer's paired gain against variance was −.00660 [−.01858, .00075], against coarse −.00444 [−.01504, .00244] and against random .00051 [−.00194, .00280]. Its relative harm versus random did not reliably increase under curvature. These data cannot attribute the buyer's failure to curvature alone.

## Mechanism checks

On 92422 even the straight problem deteriorated from .02193 to .04022 under projected acquisitions while variance reached .00719. The curved counterpart went from .17704 to .20189. Keeping the initial programs and just refitting them scored .14632 there. Forecast uncertainty is an imperfect proxy for the effect of a purchase. In the curved condition the average squared surprise was .05578 versus predicted variance plus measurement noise .03440. Six replies deviated by over three predicted standard deviations, but none of the five problems that deteriorated had such a reply. A trigger based on one large residual would miss them.

On the same purchases, the post hoc quadratic expansion gave the following 32-label outcomes. The comparison holds the number of fit attempts equal. Positive differences favor adding the option of a curved decision surface.

| Actual surface | More straight fits | Allow curvature | Paired gain, 95% interval |
|---|---:|---:|---:|
| Straight | .004987 | .005213 | −.000226 [−.000473, −.000036] |
| Curved | .012306 | .007487 | .004818 [.000987, .010109] |

The expanded model helped in 21 of 24 curved histories at 32 and the gain stayed positive at .002956 without its best history. At 12 the gain was .003358 [.000268, .008962], falling to .000829 without 92415. It chose at least one curved program for 17 of 24 straight histories at 32. Keep the added terms as an experimental option. Test whether excess flexibility can be suppressed without knowing the regime. These secondary intervals are descriptive and unadjusted.

Summed panel durations were 215.228 seconds for the main test, 58.502 seconds for replay, 74.467 seconds for the additional search. They can overlap. All 960 replies and 240 endpoint scores matched. No further tuning on these problems.

## Mechanism and scope

[Locked test](https://github.com/fnstggl/agentrs/blob/707f018b937a649b29a85a81c3242025fcb1f43f/evidence/aim_plan.md) · [Live investigator and host](aim.cjs) · [Results](aim_results.json) · [Analysis](audit_aim.py) · [Checks](aim_checks.json) · [Reconstruction](check_aim.cjs) · [Verification](verify_aim.py) · [Forecast data](aim_surprise.json) · [Forecast reader](surprise_aim.py) · [Additional operation search](bend.cjs)

Start with the same learned components and four practice investigations as the [transfer experiment](prior.md). One recipient per history retains the straight boundary. For the other, the simulator bends the boundary by a signed quadratic function of the tangential coordinate. They share graph, input draws, readout and noise. Every task uses the operation that can change. The investigator sees no regime tag. Results concern a synthetic change within one task generator.

After each measurement, screen all graph and boundary hypotheses, refine 16 graphs, then consider 96 new inputs. All arms compute the same forecasts. Each hypothesis predicts both proposed observations and 96 independent reference inputs. The projected policy seeks the largest average squared covariance between a candidate and the reference predictions, divided by the variance of the candidate plus .001. This approximates the value of a linear correction. The actual update can replace entire programs and is nonlinear. The recurrent state consists of recorded observations, a reusable belief and a cache of features. The acquisition formula was supplied by the author. It does not learn an experiment policy autonomously.

The masked arm substitutes the forecast for each observation while planning, then reconstructs the final decision on the true measurements. The live and masked policies see the same initial state. Each independently purchases four times. The test compares policies, with true measurements retained even when the policies diverge. Continuation adds the same 20 passive observations to each arm's own 12.

The post hoc search adds three general quadratic terms to the gate (squares and a product) with random coefficients. Its control spends the same candidate fits perturbing only the linear gate. Both retain the standard fine grid and reuse its shortlist. The researcher knew the generator had curvature when proposing this test. Even a positive result would establish the value of this supplied expansion on existing purchases only.

## Costs and verification

Each history includes 256 direct operation observations plus 48 practice observations. Each of the 240 recipient paths has eight initial examples, four purchases, 20 further observations and 96 grading queries. There are 7,464,960 practice fits, 97,044,480 recipient candidate fits across six checkpoints per arm and 15,360 fresh readout fits including the locked-program control. Fit counts match, feature computations and times vary. The random comparator also computes unused forecasts. It could be cheaper alone. Initial component regressions, development and earlier training are outside these counts.

The replay regenerates every set of proposed inputs and verifies the recorded purchase and reply, then independently reconstructs all 240 final 12-label deployments without the online cache. It checks row membership and terminal inference rather than re-optimizing the recorded action. The fixture changes real replies, checks that the live decisions change and the masked sequence stays fixed, then restores the initial run. The reader rejects six corrupted copies. The verification and exploratory runs each repeat practice. They use another 16,174,080 and 14,432,256 recipient candidate fits respectively. The latter counts the common coarse screening, the full fine score and both additional doubled grids. All are internal checks using shared modules. No human baseline or recursive evaluation.

## Reproduction

Run in Node 24.24.0 and Python with NumPy. The original records include elapsed times. If regenerating in another directory, recreate all summaries before verification.

```sh
node evidence/check_aim.cjs fixture
for k in {0..5}; do
  node evidence/aim.cjs $(seq $((92400+4*k)) $((92403+4*k))) > evidence/aim_$k.jsonl
  node evidence/check_aim.cjs evidence/aim_$k.jsonl > evidence/check_aim_$k.jsonl
  node evidence/bend.cjs evidence/aim_$k.jsonl > evidence/bend_$k.jsonl
done
python evidence/audit_aim.py > evidence/aim_results.json
python evidence/verify_aim.py
python evidence/surprise_aim.py
```
Raw histories [0](aim_0.jsonl) [1](aim_1.jsonl) [2](aim_2.jsonl) [3](aim_3.jsonl) [4](aim_4.jsonl) [5](aim_5.jsonl)

Replayed [0](check_aim_0.jsonl) [1](check_aim_1.jsonl) [2](check_aim_2.jsonl) [3](check_aim_3.jsonl) [4](check_aim_4.jsonl) [5](check_aim_5.jsonl)

Expanded [0](bend_0.jsonl) [1](bend_1.jsonl) [2](bend_2.jsonl) [3](bend_3.jsonl) [4](bend_4.jsonl) [5](bend_5.jsonl)
