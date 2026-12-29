# Can evidence change a deployed computation?

[Plan and tested source](https://github.com/fnstggl/agentrs/tree/e9ce99b59ba964723f337fa85d64079893d8aff3/evidence). The V8 implementation of the previous linear stopping learner reproduces 172 purchases and mean .00539073 MSE on 180 archived Python traces. It was fitted only on the six earlier training histories. The graph engine here is independent of the worker and Python episode paths. V8 ran the functions directly. Node entrypoints are for reproduction.

## Paired results

Each column has 96 synthetic problems from the same twelve independent component banks. Rates and bounds use histories as the units. Loss is on the same held-out inputs, lower is better. Choose the tree first and freshly fit only its affine readout on the recipient's own labels.

| Selection | Unchanged components | Boundary moved |
|---|---:|---:|
| 8 initial | .12275 | .14846 |
| Keep initial tree, same new data | .10161 | .12299 |
| Choose tree on other twin's replies, same final data | .14754 | .15789 |
| Live stop and revision | .02360 | .07431 |
| Passive order, inherited live counts | .07356 | .10347 |
| D-optimal, inherited live counts | .02666 | .07679 |
| Active, exactly two | .04453 | .10057 |
| D-optimal, exactly two | .04959 | .10785 |
| Passive, exactly two | .10881 | .13656 |
| Active, exactly eight | .02859 | .07288 |
| D-optimal, exactly eight | .02176 | .07142 |

**The evidence changes useful structure.** Held minus live .07801 [.05403,.11086] and crossed minus live .12393 [.08861,.16989]. After the shift these are .04868 [.02120,.08263] and .08358 [.04332,.13761]. Restoring the answers restored every trace and tree. No pooling weights changed at deployment. Ordered exact tree matches rose from 29 to 79 of 96, or 19 to 54 after the shift. The weaker condition of using the correct twin column and excluding its alias held in 92 and 78 respectively. Mean regret choosing the best of eight fell from .21615 to .02843 vs the held tree, and .25724 to .12420 after the shift.

**The active sampling claim failed.** At two purchases the advantage vs D-optimal was .00506 [-.00911,.02292], shifted .00728 [-.01467,.03107]. D-optimal tested the correlated columns separately on the first decision in 48/48 pairs, variance in 28/48 or 26/48 shifted. Each live case eventually separated them. Knowing which inputs are tied makes a cheap linear design unusually effective here. The inherited-count comparison shares live stopping information. This test gives no specific advantage to learned stopping.

## Why eight more measurements sometimes fail

An exploratory check with the same bought rows, supported by tied_audit.cjs and tied_diagnostic.json, gives the true tree at the learned operators (.01454, shifted .05806), or the true operators under the selected tree (.01497, shifted .05934). Both together give .00118 and .00113. They interact. Merely swapping operators does not undo a wrong tree previously selected using those operators. No privileged arm contributes training or official predictions.

Two histories (2 and 9) account for every unshifted live loss above .10. The surface learner tested 180 splits versus one smooth fit, choosing the best on 32 validation points. It split the smooth component in all 12 banks. Learned split estimates on the actual conditional component were also off, e.g. history 9 inferred zero offset versus .142 with a different slope. A discrete branch error can propagate through an entire nested expression.

## Cost and scope

Twelve banks of 256 practice labels, the same histories reused across regimes. Each problem starts with eight measurements, 48 unlabeled offers, and 96 unseen evaluation labels. Live extra purchases 366 and 583. Each decision or final fit tries 2,200 trees. Live search fits 1,016,400 and 1,493,800. Including alternate schedules, crossed trials and restoration, 8,751,600 and 10,183,800. These counts exclude surface training, test readout fits, a pilot on history 900, diagnostics and the earlier teaching traces and optimizer from stopping.md. Elapsed panel times in the V8 environment were about 38 and 53 seconds including comparison arms, excluding policy fit, imports, audit and report. No processor-time comparison. Individual losses, actions, forecasts and structures are in tied0-3.jsonl and shifted0-3.jsonl. Full intervals in tied_summary.json.

The simulator supplies separate black-box measurement channels and an expressive grammar. Discovering which existing operations apply in a new arrangement is narrower than inventing a new primitive. These results say nothing direct about human performance, real-world tasks, or recursive improvement.
