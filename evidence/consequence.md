# What happened when the reward went through the pupil?

[Locked plan](https://github.com/fnstggl/agentrs/blob/35da5b6be4f9d7b2b6cc387e99ddb26061635bbe/evidence/consequence_plan.md) · [Training code](../swm/src/swm2/v3gpu/consequence.py) · [Results](consequence_results.json) · [Arithmetic check](consequence_audit.json)

**Do not promote this updater.** The primary advantage is .00302 MSE with a paired interval spanning zero [-.00111, .00761]. Its third generation loses to the first by .00396 [.00099, .00722]. The same compute and practice with the conventional moment rule gave essentially the same final performance. The fixed product of input leverage and program disagreement was better by .01961 [.00246, .03974].

## What changed

The teacher's old objective asks how well it trains a question policy. The new one asks how well it trains another updater which then trains that policy. We differentiate through three steps of a fresh updater, each with an inner four-step policy, then four steps of a new policy and grading on another practice history. Every matched continuation calculates both gradients. Only one feeds each update. In the self-trained arm the gradient dot product was negative in 51 of 96 parent updates. This describes the local signals, not the outcome of taking a finite step.

| Teacher | Policy trained directly | Policy trained by a fresh pupil |
|---|---:|---:|
| Original | .13735 | .15876 |
| Self 1 | .14341 | .15308 |
| Self 2 | .16605 | .15350 |
| Self 3 | .16175 | .15704 |
| Self 3 with direct objective | .14776 | .16006 |
| Frozen teacher continuation 3 | .16466 | .15954 |
| Conventional continuation 3 | .16107 | .15717 |
| Conventional moment rule | .14310 | .15441 |

Each value averages four starts and 64 new synthetic problems in 16 fresh histories. The solver only sees eight examples and one paid answer. Query labels are withheld from it. The 112 choices per recipient share a table of all possible one-purchase grades. For each recipient one rotating generation-three pupil also ran through the actual caller and final deployment. Its result had to agree with the reconstructed grade to .00002. Intervals resample whole histories after averaging starts, conditional on this practice archive. Secondary comparisons have no multiplicity adjustment.

Pupil choices changed on 99 of 256 comparisons against the direct objective. Three starts favored the new objective and one favored direct. Against the frozen teacher, the gain of .00250 [.00039, .00478] only held in two starts. Against conventional continued training it was .00013 [-.00221, .00289]. This does not support dependable improvement in the ability to train new learners.

## What did improve

For the 64 live decisions, the initial program refitted on the nine labels scored .17800. Reselecting the program and refitting on exactly those labels scored .15700. The gain is .02100 [.00650, .03806]. Only 29 sets of predictions changed and only ten programs changed their tree. The choice of question remains weak. Random choice in expectation scores .15436 and the fixed product heuristic .13743. Retrospectively taking the best of 48 possible answers per problem would give .05979. This requires the evaluator and is unavailable to the investigator. Even then ten problems have error above .1.

## Where the revision gain came from

The [post hoc crossover](consequence_swap.py) replays each recorded action and fits all eight combinations of initial and final tree, operation signs, and gate boundary on the same nine rows. The unchanged and fully revised endpoints reproduce the original grades. There is no selection on the new scores. [Per-case results](consequence_swap.json).

| Part changed | Gain when changed alone | Loss increase when removed from full revision | Mean contribution over all six change orders |
|---|---:|---:|---:|
| Wiring | -.00752 | .01676 | .00456 [-.00515, .01654] |
| Signs | -.00485 | .01533 | .00519 [-.00221, .01765] |
| Gate orientation and offset | .00712 | .01548 | .01125 [.00068, .02270] |

Changing wiring alone hurt on average. With signs and boundary already updated, the wiring helped six and hurt four. The last column allocates interactions by averaging marginal gains over all six orders. Its sum reproduces the full gain before rounding. The most consistent signal in this diagnostic is revision of the gate. The experiment cannot establish a standalone architecture advantage. A signed composition can need several coordinated changes to remain useful.

## Cost and checks

[Cost](consequence_cost.json) covers the new banks (109.81 CPU seconds, 34,304 labels), locking (23.93), reproducing (22.09) and the downstream experiment (51.33). Total 207.17 CPU seconds plus 32.98 for the retrospective crossover. The shared [practice archive](inquiry_cost.json) used 72.25 seconds of bank learning and 60.56 seconds to generate counterfactuals. Charge those stages when starting from scratch. Main evaluation used 16,742,400 search and counterfactual candidate fits plus 192 diagnostic or deployment readouts. Crossover replay adds 4,454,400 search fits and 640 readouts. No claim of compute parity with a fixed policy. Design work, unit tests and earlier experiments cost extra.

The standalone reader checks all start means and controls from action IDs and outcome tables. The tests include a finite difference through the whole pupil path and an intervention on the update rule. The run of 37 evidence tests passed. These are author checks. There was no external replication or human comparison.

    python evidence/audit_consequence.py
    python evidence/consequence_study.py read evidence/consequence_?.jsonl
    python evidence/consequence_swap.py evidence/consequence_?.jsonl

The last command requires the operation caches from the locked plan. Keep the fixed acquisition methods as controls. The next useful target is the ability to predict how a potential answer changes the deployed program. Another generation of this coordinate updater has low priority.
