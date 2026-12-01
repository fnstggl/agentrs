# R8 / R9 - strategic RL for one persistent learner (pre-registered 2026-12-01, before any RL result)

## Question
Can experience-driven policy optimisation make Ornith better than Ornith on *unfamiliar* environment instances and
families - i.e. acquire strategy (how to explore, experiment, read feedback, exploit, recover) rather than facts - and
does that acquired intelligence make subsequent learning in an unfamiliar family faster?

## Mechanism (upstream, see third_party/*/PROVENANCE)
One LoRA (rank 16, Ornith attention + linear-attention projections) trained by LightningRL-style GRPO:
verl's GRPO advantage computed once per rollout over the G rollouts of the same task, broadcast to every LLM call
of the rollout (Agent Lightning), per-rollout-mean dual-clip PPO (Agent Lightning; clip 0.2/0.28, c = 3), fully
on-policy (behaviour log-probabilities from the sampling pass), AdamW lr 2e-5, no KL to the base (drift is measured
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

## Not claimed without evidence
A training-curve rise is not a result; only test-instance outcomes against frozen Ornith are. If RL does not beat
frozen Ornith on test instances, report which of experience quality (all-equal groups = no signal), the objective,
capacity or exploration was limiting (group reward variance, share of trained rollouts, entropy of calls).
