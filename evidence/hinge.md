# Revising a switch inside a learned program

[Design frozen before testing](hinge_plan.md) · [Model](hinge.cjs) · [Execution](hinge_panel.cjs) · [Paired estimates](hinge_results.json) · [Audit](hinge_audit.json)

**The combination passed. Neither component passed its separate attribution test.** On 96 new source histories with related changes the combined intervention lowered query error by 42.9% after eight additional measurements and 43.4% after refitting on 32. Much of the gain comes from preventing large errors.

| Model | 8 initial | +1 | +2 | +4 | +8 | Common 32 |
|---|---:|---:|---:|---:|---:|---:|
| Previous deployment | .02475 | .02119 | .01570 | .01069 | .01011 | .00948 |
| Piecewise boundary | .02213 | .01894 | .01365 | .00685 | .00840 | .00797 |
| Transfer to branches | .02466 | .02123 | .01629 | .01079 | .00899 | .00888 |
| Both | .02211 | .01890 | .01336 | .00632 | .00577 | .00537 |
| Both on previous purchases | .02211 | .01889 | .01361 | .00674 | .00638 | .00557 |

The combined improvement is .00433 [.00099, .00969] at +8 and .00412 [.00067, .00965] at common 32. Keeping experiment IDs fixed gives .00373 [.00031, .00911] and .00392 [.00042, .00950]. Gains survive refitting the amplitude, posterior and output on the same labels. Source components are frozen. Stable and misleading changes met the .005 protection margin but misleading error still rose .00831 to .01134 after two purchases. This does not establish reliable rejection.

The old switch made a single polynomial approximation to a discontinuity. We estimate which conditional function produced each calibration response from their relative residuals. We fit a variable number of slope changes in the boundary by a penalized logistic model. This changes the executable computation at every use of the switch, including within the experiment buyer. Both branches can borrow a prior for which coefficients vanish or recur up to sign from eight historical smooth functions. Search, robust weights, knot family and transfer route were engineered. Counts, locations, slopes, coefficients and the resulting program depend on experience. The simulated boundary really is piecewise linear. This is a favorable model class.

## How broadly did it help?

At common 32 the combined model won 55/96 histories and tied 11 within 1e−12. Median gain .000032. History 2146 accounts for 53% of the total, falling from .26091 to .05011. History 2119 fell from .07530 to .00118. History 2168 worsened .02435 to .03432. Dropping the largest three wins leaves an exploratory mean gain of .00081. At most .01 error, 87.0% versus 83.3% of individual recipients passed at 32. After just four additional observations 88.0% versus 80.2% passed. These are descriptive rates at discrete checkpoints. The registered criteria concern continuous error.

Combined beat each single intervention. Individually, the boundary change failed the standalone cold test and transferring the prior alone was uncertain. Repeating the fit in full also differs from either alone. Credit only the combination pending replication.

## Cost and checks

Same observation counts, including 2,144 history measurements, 145 source measurements with component access and 8 to 32 current ones. Existing practice for the correction prior carries over. The intervention also runs extra program searches. Summed worker time across conditions was 323 seconds setup and 423 seconds evaluation, excluding earlier history generation, training, pilots and checks. This does not show lower total compute.

From evidence run `node hinge_check.cjs $(printf 'hinge_%s.jsonl ' $(seq 0 23)) > hinge_check.jsonl` then `python audit_hinge.py > hinge_audit.json`. [Replay](hinge_check.cjs) checks construction and observations, reruns both principal agents, verifies fixed IDs and recomputes first, last and common scores via a separate predicate, path execution and centered fit. All 5,760 numerical checks agreed to within 6e−13 relative to one plus the absolute reference. The [Python audit](audit_hinge.py) separately reproduced paired contrasts. The generator and basic components are shared.
