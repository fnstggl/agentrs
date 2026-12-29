# Why the last answer can hurt

These are follow-ups on the same 16 synthetic histories and 64 problems as [the allocation test](allocate.md). They were chosen after seeing failures. All differences use lower held-out mean squared error as better. Intervals are descriptive paired history bootstraps using the same settings as the allocation test. No independent replication is claimed.

## Three different causes

Each problem starts with eight observations. The investigator pays for four more, uses the shared research_episode entry point and returns eight executable programs. Deployment freshly fits each output scale and offset, then averages predictions on 96 independent inputs. The original solver makes wide searches at observations 8 and 12. We moved the second search to 11, keeping the same 284,192 candidate fits per problem. This allows the next acquisition to challenge the new shortlist. At 12 it can still reweight all 4,000 remaining candidates.

[Code](validate_edit.py) · [Raw cases](validate_rows.jsonl) · [Audit](audit_validate.py) · [Results](validate_results.json)

| Decision at the final purchase | Mean error |
|---|---:|
| Original | .06491 |
| Earlier search, forced original question | .06274 |
| Earlier search, new question allowed | .05597 |
| Earlier search, freeze 11-label programs and refit heads on 12 | .05020 |
| Stop at 11 after earlier search | .04994 |
| Average frozen and revised predictions, twice the deployment size | .04811 |

All first three purchases, their forecasts and their errors matched. The last purchase changed in 16 cases. The gain from moving the search with the question held fixed was .00217 [−.00480, .01255]. Letting the question change added .00677 [−.00017, .01898]. The total .00894 [−.00038, .02207] was positive in seven histories. Excluding histories 4 and 11 leaves about .00016. The last purchase helped in 11 histories on average within each history, yet its overall mean effect was harmful. No promotion.

Three cases deteriorated by more than .1 between nine and twelve observations in the original run. One did under earlier search. The interventions show why these failures require different remedies.

| History, slot (zero based) | Original | Earlier, same inputs | Earlier, free choice | Freeze programs at 11, refit on 12 |
|---|---:|---:|---:|---:|
| 4, 2 | .523 | .622 | .243 | .299 |
| 11, 3 | .509 | .229 | .229 | .206 |
| 11, 1 | .607 | .609 | .609 | .140 |

In the first case, changing the question mattered. In the second, changing when proposals competed helped on the exact same observations. In the third, a destructive choice happened even in a fixed shortlist. The [diagnostic](inspect_shift.py) and [trace](shift_example.txt) show that the twelfth response was −.683. Most exported programs had predicted about −.10. The subsequently leading candidate rose from .000752 to .162629 weight. The newly selected programs explained the observed data closely, yet their fitted absolute slopes jumped from 1.29–1.31 to 2.05–2.33. The effective number of candidates actually rose from 7.23 to 12.70. These were several variants of a different explanation that extrapolated poorly. The support MSE in the trace evaluates both sets on all twelve rows, with their original heads.

## Could the learner detect the error?

[Calibration](../swm/src/swm2/v3gpu/calibration.py) · [Replay](calibrate_program.py) · [Raw records](calibration_rows.jsonl) · [Audit](audit_calibration.py) · [Results](calibration_results.json)

On the original late schedule, estimate typical log absolute slope and offset from the inferred programs on the eight earlier four-input tasks. At export only, multiply the probability of each candidate by 0.01 + 0.99 exp(−squared standardized distance / 2). This keeps a route for unprecedented mechanisms. Purchases, forecasts, answer errors and original losses were exactly reproduced. Local calibration gave .05978 versus .06491 plain, .06243 repeating two calibration tasks, .06480 under a fixed prior, and .06052 pooling 15 other histories with more experience. The local gain at twelve was .00513 [−.00051, .01565]. Without its best history it was .000015. All methods had three large regressions. The targeted 11,1 case fell to .27731, but other histories' priors already achieved .35950 and a fixed prior .34740. No robust evidence that this solves replacement.

[Privileged diagnostic](allocate_oracle.py) · [Per-case measurements](allocate_oracle.json)

Supplying the hidden wiring on the original purchases but leaving orientation, gate edits and the readout to the solver gave .02933, a .03558 improvement [.00387, .08152]. Picking the single best of those 500 candidates **using the grade** gave .01098. With the true operations too, simply refitting the readout gave .00108. These use information unavailable to the learner. They localize losses to both structural uncertainty and imperfect operations. They do not establish how much of that uncertainty can be resolved with twelve answers.

## Work and limits

All tests reuse the [typed bank and original trajectories](allocate.md), including the original failed preparation. Additional timing runs used 80 episodes (16 different forced controls), 320 purchases including repeated observations, 22,735,360 target fits, 3,440,640 practice fits and 1,920 fresh head fits. CPU seconds were 37.76 for preparation and 88.99 for execution and grading. Calibration used 64 episodes, 256 purchases, 18,188,288 target fits, 3,440,640 practice fits and 12,800 fresh head fits including counterfactuals. CPU seconds were 38.65 and 91.00. The privileged comparison took 1.18 CPU seconds and 32,000 candidate fits plus 64 exact readouts. The printed single-case inspection repeats one practice history and one earlier-search episode (215,040 practice fits, 284,192 target fits and four purchases), untimed. Small tests and audit overhead are outside these figures. No all-in speedup, general-purpose intelligence or recursive improvement result follows.

Run from the repository root with the CPU environment and banks in [the original plan](allocate_plan.md). The audit scripts consume the committed records.

```sh
python evidence/validate_edit.py {0..15} > /tmp/validate_rows.jsonl
python evidence/audit_validate.py
python evidence/inspect_shift.py
python evidence/allocate_oracle.py
python evidence/calibrate_program.py > /tmp/calibration_rows.jsonl
python evidence/audit_calibration.py
python evidence/test_calibration.py
```
