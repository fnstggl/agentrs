# R8 / R9 - strategic RL for one persistent learner (pre-registered 2026-12-01, before any RL result)

## Question
Can experience-driven policy optimisation make Ornith better than Ornith on *unfamiliar* environment instances and
families - i.e. acquire strategy (how to explore, experiment, read feedback, exploit, recover) rather than facts - and
does that acquired intelligence make subsequent learning in an unfamiliar family faster?

## Mechanism (upstream, see third_party/*/PROVENANCE)
One LoRA (rank 16, Ornith attention + linear-attention projections) trained by LightningRL-style GRPO:
verl's GRPO advantage computed once per rollout over the G rollouts of the same task, broadcast to every LLM call
of the rollout (Agent Lightning), per-rollout-mean dual-clip PPO (Agent Lightning; clip 0.2/0.28, c = 3), fully
on-policy (behaviour log-probabilities from the sampling pass), AdamW lr 5e-5 (2 optimiser steps per iteration), no KL to the base (drift is measured
instead with the R5 capability probe). Reward = the episode's verified discounted return (CAM Live realised_return,
gamma 0.9) over independently verified progress and the verified objective check - no novelty, validity or
tool-success shaping.

## Families (hidden mechanics are CAM Live's, unchanged)
- servicelab: hidden prerequisite DAG + compatible variants per world (20 decisions).
- workshop (HMX): hidden Poisson yields and jam probabilities of 5 stations x 4 recipes; reach a target total within
  12 runs (target = 0.45 x oracle x 12: scripted explore-then-exploit reaches it 54%, random 13%, oracle 99%).
- mech (MECH): hidden f(x, y) of three undisclosed forms; measure / fit a hypothesised form / submit; R^2 >= 0.9 on
  held-out inputs within 14 actions.
Instances: training seeds 10000-19999 (fresh every task), validation seeds 20000-20005 (checkpoint choice only),
test seeds 30000-30023 (final evaluation only).

## R8 - all three families
Train on all three families. Primary outcome: verified return on test instances, RL adapter vs frozen Ornith (same
tasks, seeds, budgets, inference settings), paired by test instance, per family and pooled; cluster bootstrap +
sign-flip p by instance. Secondary: achievement, invalid calls, decisions to success, the learning curve on
validation instances, capability probe (task accuracy, unrelated tool use, KL drift).

## R9 - transfer to an unfamiliar family and learning speed (compounding test)
1. Train on servicelab + workshop only; evaluate zero-shot on mech test instances vs frozen (cross-family transfer
   of strategy).
2. Continue GRPO on mech from (a) the servicelab+workshop adapter and (b) a fresh adapter, identical budgets and
   seeds; compare mech validation/test return after k = 0, 5, 10 iterations. "Experienced CAM learns faster" is
   supported only if (a) exceeds (b) at matched k beyond its zero-shot head start (the difference at k > 0 larger
   than at k = 0), i.e. the learning rate itself, not only the starting point, is higher.

## Amendments before any R8 result (from a 2-iteration smoke test, 2026-12-01)
- Frozen Ornith never submitted on mech (it measured until the budget ran out: 0/12 validation episodes), so GRPO
  could get no signal there; workshop and mech observations now end with "[k actions left]" (the remaining budget, which
  any budgeted agent knows; ServiceLab observations are unchanged). This is information, not reward shaping.
- Each update trains a random subset of at most 6 transitions per rollout (the per-rollout token mean is estimated on
  the subset) to keep an iteration near 6-7 minutes on the one available GPU.
- Rollouts are sampled by vLLM 0.26 (LoRA served from the trainer's adapter each iteration; its sampled-token
  log-probabilities agree with transformers + PEFT to 0.0003 nats mean, 0.055 max on 225 tokens), training is
  transformers + PEFT on the same GPU (vLLM sleep mode in between).
- R8 run: 25 iterations x 6 tasks (2 per family) x 8 rollouts.

## Not claimed without evidence
A training-curve rise is not a result; only test-instance outcomes against frozen Ornith are. If RL does not beat
frozen Ornith on test instances, report which of experience quality (all-equal groups = no signal), the objective,
capacity or exploration was limiting (group reward variance, share of trained rollouts, entropy of calls).

## R9 run specification (fixed 2026-12-01 before any R9 rollout; R8 validation curve known, R8 test result not yet)
- Experience: 25 iterations on servicelab + workshop (6 tasks, 8 rollouts, same settings as R8, seed 0).
- Mech learning: 10 iterations, 6 mech tasks x 8 rollouts, training seed 1 for both arms (identical tasks), fresh
  optimiser; (a) initialised from the servicelab+workshop adapter after 25 iterations, (b) a fresh zero LoRA.
- Test: mech seeds 30000-30023 x 4 repetitions for frozen, sw25 (k = 0), exp5/exp10, fresh5/fresh10 (two eval runs
  on identical seeds because vLLM serves at most 4 adapters side by side); servicelab + workshop test x 2 reps for
  frozen and sw25.
- Statistic (scripts/compounding_report.py): per instance, D0 = sw25 - frozen, Dk = expk - freshk, and Dk - D0,
  cluster bootstrap and sign-flip p over the 24 instances. One training seed per arm: a positive Dk - D0 is a
  first indication, to be replicated with further training seeds before it is called a result.

## R9r - replication of the mech stage, and retention (fixed 2026-12-01 after R9's seed-1 result, before any R9r run)
R9 (training seed 1) gave D5 - D0 = -0.113 and D10 - D0 = -0.067 (p <= 0.003). Those intervals cover variation over
test instances only, not over training runs: with one run per arm a single unlucky update (exp's validation and test
return both dip at k = 5) can decide the sign. R9r repeats the mech stage with training seeds 2 and 3 for both arms
(fresh: new LoRA; exp: from the same sw/adapter_it25), every other setting as R9.
- Test: mech seeds 30000-30023 x 4 repetitions; arms exp5/fresh5/exp10/fresh10 of each seed (suffix _s2, _s3), one
  eval run of 4 adapters per seed. D0 is R9's (frozen and sw25 on the same instances; the experience stage is shared).
- Statistic: Dk - D0 per training seed (as in R9) and the per-instance mean over seeds 1-3, cluster bootstrap and
  sign-flip p over instances; plus the sign of each seed's estimate.
- Decision rule: "experienced CAM learns mech faster" only if the 3-seed mean D10 - D0 > 0 with the CI excluding 0 and
  at least 2 of 3 seeds positive; "slower" by the symmetric rule; otherwise "no detectable difference in learning
  rate". The experience stage itself (one sw run, seed 0) is not replicated: the conclusion is about this experienced
  adapter.
- Retention (descriptive, the gate experiment's requirement that a new adapter be compared with the previously accepted
  one): exp10 and fresh10 of seed 1 on servicelab + workshop test seeds x 2 repetitions, against sw25 and frozen
  from R9's eval_sw (same instances).
