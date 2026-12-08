# CAM-REHAB-B6 summary (REHAB-B operator on REHAB-A's research copy)

REHAB-A's `cam_live` agent driven by REHAB-A's evaluator (2 warm-started runs x 10 episodes, promotion at each run end). Census: learner entry points are transactions; the seal is checked after every agent event.

| seed | writes outside the learner's entry points (event: detections -> entries) | census run bitwise = raw | governed: bypass detections | governed bitwise = raw | hash chain | state entries | promotions had a baseline |
|---|---|---|---|---|---|---|---|
| 0 | agent.decide: 110 -> aux:lcl_state, rng:agent_rng; agent.end_episode: 18 -> aux:anchors; agent.verified: 110 -> aux:lcl_state | True | 0 | True | True | 257 | [False, False] |
| 1 | agent.decide: 96 -> aux:lcl_state, rng:agent_rng; agent.end_episode: 18 -> aux:anchors; agent.verified: 96 -> aux:lcl_state | True | 0 | True | True | 257 | [False, False] |

What each learner entry point wrote (seed 0): 
- `learner.fast_update`: aux:fast
- `learner.frequent_update`: aux:sched, opt:experiential:hyper., opt:experiential:model.act_enc, opt:experiential:model.attend, opt:experiential:model.core, opt:experiential:model.fast_prior, opt:experiential:model.feature_map, opt:experiential:model.goal_enc, opt:experiential:model.q_emb, opt:experiential:model.tok, opt:experiential:model.trunk, opt:heads:hyper., opt:heads:model.heads, param:model.act_enc, param:model.attend, param:model.core, param:model.fast_prior, param:model.feature_map, param:model.goal_enc, param:model.heads, param:model.q_emb, param:model.tok, param:model.trunk, rng:learner_rng, rng:provider_fast_prior, rng:provider_lcl, rng:provider_retention_gen, rng:store_rng
- `learner.promote`: aux:promotion, aux:retention_sets
- `learner.warm_start`: aux:fast, aux:promotion
