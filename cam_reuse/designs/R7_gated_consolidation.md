# R7 - gated multi-cycle consolidation (pre-registered 2026-12-01, before any result)

Question: R6's weights-only lifetime kept improving over frozen Ornith but drifted (invalid calls 5 -> 21 -> 17 per
block, retention partial). Does (a) an acceptance gate that rejects harmful updates, (b) replay of earlier contexts,
or (c) a function-space anchor to the previously accepted adapter keep learning going while reducing drift?

## Splits (per world, worlds 0-7; features rotated by world so each feature has each role equally often)
- LIFETIME: 4 features, acted on one per block (blocks 0-3). Only these episodes become experience.
- VALIDATION: 2 features. The only data any acceptance gate looks at.
- HELD-OUT: 2 features. Never used for any decision. Primary scientific outcome.
Evaluation episodes (any role) never enter experience, facts or consolidation.

## Cycle b (b = 0..3)
1. act on lifetime feature b with the world's accepted adapter (frozen Ornith before the first acceptance);
2. records so far -> grounded facts (frozen extractor, max 2048 new tokens: R6's 1024 cap truncated 5 of 32 world-cycle
   extractions, worlds 0/5/7 - a change applied to every arm) and self-posed practice contexts;
3. candidate = accepted adapter + 30 steps of facts-teacher on-policy distillation (tail-bucket reverse KL, lr 2e-4,
   the R2g/R6 recipe), contexts per the arm's recipe;
4. evaluate the candidate on the validation and held-out features x 2 replicates (temperature 1.0, seed 500+b;
   frozen: all 8 features, seed 900; cycle 0, computed before this was trimmed: all 8 features);
5. gate (per world): accept iff mean verified return on the 2 validation features x 2 replicates >= the accepted
   adapter's (frozen's before any acceptance). Arms without a gate accept every candidate (the decision the gate
   would have made is recorded).
After cycle 3: the final accepted adapters of every arm, fresh evaluation on all features x 3 replicates (seed 777);
capability probe (R5) on the final accepted adapters.

Cycle 0 is the same for every arm (no earlier contexts, nothing accepted) and is computed once (`shared/`).

## Arms
| arm | contexts | anchor | gate |
|---|---|---|---|
| replay_all (R6 recipe) | all decision contexts so far + practice, uniform | - | accept all |
| replay_gate | same | - | validation gate |
| anchor_all | same pool and sampling | reverse KL to accepted adapter on earlier contexts, beta 1 | accept all |
| current_all (no replay) | current block's decision contexts + newly posed practice only | - | accept all |

Amendment (2026-12-01, before any arm result; cost: evaluation is ~3 min per 16 episodes on one 3090): per-cycle
evaluations cover validation + held-out features only (retention and pre-test come from the final evaluation, all
features x 3 replicates), and current_all (the no-replay control) is deferred until the other three arms finish and
GPU time allows; without it, replay's own contribution is not tested (the R6 recipe replays every earlier context).

## Outcomes
Primary: held-out return of the final accepted adapters (eval_final), each arm vs frozen and vs replay_all;
paired by (world, feature, replicate); cluster bootstrap by world, sign-flip p by world.
Secondary (all from candidate evaluations eval_c0..c3 and eval_final):
- learning curve on held-out features per cycle (accepted adapters);
- latest update vs previous accepted adapter: candidate c_b vs accepted after c_{b-1}, on HELD-OUT features (the gate
  never sees them), per cycle;
- retention: lifetime features already acted on (L0..Lb) vs the same adapter lineage's earlier score and vs frozen;
- pre-test: lifetime features not yet acted on (zero-shot transfer within the world);
- invalid calls per decision (by kind: no call / unknown tool / unknown component / unknown variant);
- feedback responsiveness: actions repeating an install already shown incompatible, retrying a dependency failure
  with nothing installed since, reinstalling an installed component (violations per valid action), and the share of
  actions right after a failure that are violations;
- gate statistics: acceptance rate; agreement of validation-based decisions with held-out differences;
- capability probe (task accuracy, tool-call validity, KL drift on general text).

Interpretation rules fixed now: an arm "reduces drift" only if invalid-call and violation rates are lower than
replay_all at cycles 2-3 and held-out return is not lower; "preserves continued learning" only if the held-out
curve still rises after cycle 1. With 8 worlds x 2 held-out features x 3 replicates (48 episodes per arm) only
differences of roughly 0.1 in return are detectable; smaller differences are reported as unresolved.
