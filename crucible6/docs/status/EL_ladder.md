# Learnability ladder (workstream EL, 2026-12-06)

Question (MASTER_SPEC Part 19): is the L1 failure of Track A PPO/RND a learner limitation or an environmental /
learnability defect? Method: (1) pipeline checks for bugs that would make learning impossible; (2) a ladder of world
DISTRIBUTIONS of decreasing difficulty, all produced by the normal generator and admitted normally, selected only by
structural properties (`crucible6/src/crucible6/env/ladder.py`); (3) per level: plain PPO-RNN and PPO+RND (1 seed,
~3.1M agent-steps, the L1 pilot hyperparameters: PPO ent_coef 0.05, RND int_coef 1.0, viability signal), the random,
frozen and WAIT-only controls, and a Track D privileged scripted controller (hidden params; never evidence of
learning) as the ceiling. Metrics as in L1-A2: NET chemical energy per agent-episode (signed sum of the agent's own
REACT energy; reaction cycles net 0) and survival ticks vs WAIT-only (inaction survives exactly 300). Pilot /
validation worlds only; no sealed set was built, read or cached.

## Levels (selection on generated + admitted worlds; nothing reaches the learner but `env.observe` + the signal)

An *option* is a reaction with delta_e >= 4 x react_cost whose needed species (reactants + catalyst) are present at
t=0 (deposits or sources) and which REACT applies when the agent carries exactly its reactants (no lower-index
reaction pre-empts it).

| level | definition | config | candidates -> train / validation worlds |
|---|---|---|---|
| 0 | an option needs ONE species, and that species has >= 2 cells within Chebyshev radius 4 of every agent | deposit_fraction 0.35, deposit_max 24 | 728 -> 256 (37% match); 224 -> 64 |
| 1 | an option needs one species | default | 560 -> 256 (49%); 168 -> 64 |
| 2 | options exist; every option needs >= 2 distinct species | default | 896 -> 256 (29% after predicate + admission); 224 -> 64 |
| 3 | default distribution (= L1 pools) | default | 512 train / 128 validation |

Seeds: training `3_000_000 + level x 1_000_000 + i`, validation sha256("crucible6/ladder/L<level>/validation/i") with
the top bit set; pools cached as `pool-L*.npz` (pilot pools only).

## Pipeline checks (scripts/ladder_sanity.py; designer rewards are diagnostics only)

| check | result | verdict |
|---|---|---|
| A. reward 1 for one fixed action (EMIT 0), real worlds, VecEnv -> observe -> PPO | 0.045/step random -> 0.83/step after ~15 updates (0.25M agent-steps) | the path learns a trivial reward fast |
| B. reward 1 for a successful GRASP (perceive matter ahead + choose its species) | 0.005 -> 0.025/step in 30 updates (5x random, still rising) | perception-conditioned action is learned, slowly |
| C. reward 1 for a successful REACT (grasp reactants first) | 0.0008 -> 0.0024/step in 30 updates | two-step sequence: slow |
| D. advantage scaling, level 0, initial policy, viability signal | 263 exothermic REACT steps of 121,910 (0.2%); reward +1.90 vs -0.15 +- 0.15 elsewhere; normalised advantage +2.40 SD (others -0.005 +- 0.99); 48% of gain steps > +2 SD | rare large rewards are NOT washed out |
| obs test (tests/test_env_vecenv.py, both backends) | after GRASP the vector shows carry_k and last_ok; one step after REACT it shows denergy = (gain - 2)/32, the new carry and last_ok | the consequence is observable |
| critic | explained variance 0.6 -> 0.97-1.0 within ~1.5M steps on level 0 | value clipping slows the critic early, not a blocker |

## Results per level

RESULTS_PLACEHOLDER
