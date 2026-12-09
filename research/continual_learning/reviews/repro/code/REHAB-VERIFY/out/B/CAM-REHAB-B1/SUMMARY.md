# CAM-REHAB-B1 summary (unified learning operator)

## (a) Bypass census: CAM schedule with only the learner's logged path governed

Seeds: 3. Each row: writes detected by the seal check right after the named CAM pathway ran outside the operator.

| CAM pathway run outside the operator | detections per seed | state entries written |
|---|---|---|
| anchor_add | [4, 4, 4] | aux:anchors |
| consequence_refresh | [110, 110, 110] | aux:counters, opt:refresh, param:model.consequence, rng:learner_rng |
| ema | [27, 27, 27] | aux:counters, buffer:ema.normaliser.scale, buffer:ema.normaliser.seen, param:ema.base, param:ema.consequence, param:ema.policy, param:ema.world |
| fast | [125, 125, 125] | aux:counters, aux:fast |
| meta_policy | [27, 27, 27] | aux:counters, param:model.base, param:model.policy |
| validation loss with gradients (side effect) | [15, 15, 15] | buffer:model.normaliser.scale |

A CAM-style checkpoint (model state_dict + 2 learner optimisers + schedules) does not carry: {"aux_not_checkpointed": ["counters", "anchors", "evidence"], "aux_reset_at_warm_start": ["fast"], "non_persistent_buffers": ["buffer:model.base.trunk.b_mean", "buffer:model.base.trunk.b_mean_n", "buffer:model.base.fast_prior._tril"], "optimisers_not_checkpointed": ["refresh"], "rng_not_checkpointed": ["learner_rng", "anchor_gen", "torch", "python", "numpy"]}

## (b) Fully governed schedule

| seed | bypass detections | final state bitwise = raw | state entries | audit entries | hash chain | overhead (governed / raw time) |
|---|---|---|---|---|---|---|
| 3 | 0 | True | 334 | 704 | True | 2.48 |
| 4 | 0 | True | 334 | 704 | True | 2.37 |
| 5 | 0 | True | 334 | 704 | True | 2.55 |

Transactions per pathway (seed 0): anchor_add 4, consequence_refresh 110, ema 27, fast 125, frequent 27, meta_policy 27, per_decision 384

## (c) Rollback stress (30% of all transactions rejected after their real proposal)

618 of 618 rejected transactions restored the full state (parameters, buffers incl. non-persistent, optimiser moments and step counts, auxiliary state, sealed and unsealed RNGs) bitwise.

| pathway | rejected | bitwise restored | had written state before rollback |
|---|---|---|---|
| anchor_add | 3 | 3 | 3 |
| consequence_refresh | 96 | 96 | 96 |
| ema | 21 | 21 | 21 |
| fast | 96 | 96 | 96 |
| frequent | 33 | 33 | 33 |
| meta_policy | 21 | 21 | 21 |
| per_decision | 348 | 348 | 348 |

## (d) Non-persistent running statistic (DecisionTrunk.center_belief on)

- seed 3: undeclared write caught = True after 1 decision(s): `per_decision: undeclared writes: ['buffer:model.base.trunk.b_mean', 'buffer:model.base.trunk.b_mean_n'] (+0)`; dropped by a CAM checkpoint: ['buffer:model.base.trunk.b_mean', 'buffer:model.base.trunk.b_mean_n', 'buffer:model.base.fast_prior._tril']
- seed 4: undeclared write caught = True after 1 decision(s): `per_decision: undeclared writes: ['buffer:model.base.trunk.b_mean', 'buffer:model.base.trunk.b_mean_n'] (+0)`; dropped by a CAM checkpoint: ['buffer:model.base.trunk.b_mean', 'buffer:model.base.trunk.b_mean_n', 'buffer:model.base.fast_prior._tril']
- seed 5: undeclared write caught = True after 1 decision(s): `per_decision: undeclared writes: ['buffer:model.base.trunk.b_mean', 'buffer:model.base.trunk.b_mean_n'] (+0)`; dropped by a CAM checkpoint: ['buffer:model.base.trunk.b_mean', 'buffer:model.base.trunk.b_mean_n', 'buffer:model.base.fast_prior._tril']
