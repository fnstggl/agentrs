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

One learner seed per cell, ~3.1M agent-steps, evaluated on the level's pilot validation pool (64 worlds x 2
episodes; level 3: 128 worlds). Net chemical energy per agent-episode / survival ticks. Track D ceiling on the
first 16 validation worlds (privileged; never evidence). 95% CIs are paired bootstraps over worlds (1 seed:
indicative only).

| level | plain PPO | PPO+RND | random | frozen | WAIT-only | Track D ceiling |
|---|---|---|---|---|---|---|
| 0 | +0.54 / 280 | +0.21 / 285 | +0.71 / 129 | +0.81 / 130 | +0.00 / 300 | +2109 / 492 |
| 1 | +0.00 / 291 | +0.05 / 282 | +0.44 / 129 | +0.48 / 129 | +0.00 / 300 | +1302 / 380 |
| 2 | +0.00 / 296 | -0.77 / 177 | -0.77 / 129 | -0.77 / 129 | +0.00 / 300 | +1203 / 374 |
| 3 | +0.04 / 201 | +0.00 / 287 | +0.07 / 129 | -0.20 / 129 | +0.00 / 300 | +1154 / 365 |

| level | learner | net chem vs random | net chem vs frozen | survival vs WAIT-only | RND - plain (net chem) |
|---|---|---|---|---|---|
| 0 | plain PPO | [-2.69, +2.44] | [-2.91, +2.31] | [-20.56, -19.87] |  |
| 0 | PPO+RND | [-3.08, +2.15] | [-3.38, +2.08] | [-15.65, -14.89] | [-0.86, +0.17] |
| 1 | plain PPO | [-1.44, +0.51] | [-1.70, +0.59] | [-8.85, -8.36] |  |
| 1 | PPO+RND | [-1.39, +0.55] | [-1.65, +0.64] | [-18.83, -18.04] | [+0.00, +0.13] |
| 2 | plain PPO | [+0.28, +1.37] | [+0.21, +1.48] | [-4.09, -3.77] |  |
| 2 | PPO+RND | [-0.54, +0.53] | [-0.70, +0.69] | [-122.99, -122.14] | [-1.36, -0.28] |
| 3 | plain PPO | [-0.72, +0.68] | [-0.55, +1.10] | [-99.23, -98.25] |  |
| 3 | PPO+RND | [-0.52, +0.35] | [-0.33, +0.80] | [-13.19, -12.75] | [-0.66, +0.55] |

Level 2 note: plain PPO's net chemical energy CI vs random is above 0 only because random REACTs into endothermic reactions (-0.77) while the collapsed WAIT policy scores 0: inaction, not acquisition (this is why L1-A2 needs minimum effects and the WAIT-only gate).

Training curves (viability): net chemical energy during training never exceeded ~5 per episode at level 0 (gross positive energy ~20, ~75% cancelled by endothermic reactions); entropy stayed ~3.0 (near-uniform) until the critic became accurate (explained variance 0.97-1.0), then collapsed to WAIT (level 0: after ~2M steps; level 2: by ~1.6M).

**Check E** (level 0, same learner and budget, designer reward = the agent's own net chemical energy per tick / 16, no upkeep or action costs; diagnostic only): net chemical energy +14.86 per agent-episode on the level-0 validation pool (3.8 successful REACTs; random +0.71, frozen +0.81, viability-PPO +0.54; ceiling +2,109), still rising at 3M steps, no collapse; survival 141 (this reward ignores survival).

## Diagnosis: where learning fails, and why

**Not an environment defect.** At every level the Track D controller (grasp the most accessible option's reactants,
REACT, release unneeded matter; hidden params) acquires 1,150-2,100 net chemical energy per agent-episode and
survives 365-492 ticks (WAIT-only: 0 and 300). The observation carries what is needed (carried species, the front
cell's matter, last action / success, denergy one step after REACT: tested on both backends), a trivially learnable
reward is learned in 0.25M agent-steps through the same VecEnv/observe/PPO path, and rare large rewards produce
large normalised advantages (+2.4 SD). No pipeline bug was found.

**Where it fails: already at level 0.** With the viability signal, plain PPO and PPO+RND fail at every level,
including level 0 (single-species decomposition with abundant reactant beside every agent and a 2,109 ceiling):
they never learn targeted acquisition (training net chemical energy <= 5 per episode, entropy ~3.0 = near-uniform,
REACT and GRASP at their uniform shares), and once the critic becomes accurate (explained variance -> 0.97-1.0) the
policy collapses toward WAIT (final survival 177-296 ticks, always below WAIT-only's 300; net chemical energy
between -0.77 and +0.54, never above the controls by more than noise). The ladder does not
reveal a level where learning starts: it fails below the easiest level we can make without scripting.

**Why (two learner-side causes, separated by check E):**
1. *The viability signal's dense component is a cost gradient that points to inaction.* Summation by parts gives,
   for an agent that dies, `16 * return = -E0 + ((1 - gamma) / gamma) * sum_t gamma^t E_t`: the agent maximises its
   discounted energy level, so every action cost is penalised consistently on every tick while gains arrive only
   when a multi-step skill happens to complete. WAIT is the best response for any agent that is not yet competent at
   acquisition; PPO finds it reliably once the critic is accurate (collapse after 2-2.5M steps with ent_coef 0.05,
   ~1.1M with 0.01). RND (int_coef 1) delays but does not prevent it (novelty decays). With the cost component removed
   (check E: reward = net chemical energy of own reactions, level 0, same learner/budget) there is no collapse and
   net chemical energy rises steadily to +14.9 (random +0.7, viability-PPO +0.5).
2. *Sample efficiency of the multi-step skill.* Even under check E the learner reaches only ~0.7% of the controller's
   net energy after 3M agent-steps with near-uniform entropy: navigate/face a deposit, grasp the right species (1 of
   6), REACT only when the carry makes the exothermic reaction the first applicable one. The pipeline checks show the
   pieces are learnable but slow (successful GRASP 5x random after 0.5M steps; successful REACT 3x).

**What this means for L1.** Under the L1-A2 rule (net chemical energy AND survival vs WAIT-only) no learner passes
at any ladder level in pilots, so no L1-C is recommended for registration yet (a conditional entry for level 0 is
generated for completeness). Candidate next steps, each to be pilot-tested before any registration: (a) declare an
additional environment signal mode for *chemical intake* (energy credited by the agent's own reactions; physically
grounded, environment-provided, but a lead decision under D6-7) or train with survival + a longer discount
(gamma 0.999) so that acquisition, not inaction, maximises the signal; (b) exploration that does not decay with
state novelty (E3B / count-based on carried-species x front-cell features, or entropy schedules that do not let the
cost gradient win before the skill exists); (c) a larger budget at level 0 (check E is still rising at 3M);
(d) per-tick action costs scaled down in a declared easy level (environment change; keeps all laws hidden).

## Proposed L1-C

No ladder level passes in pilots (under the L1-A2 rule every learner fails both co-primary metrics: net chemical energy ~0 and survival below WAIT-only), so **no L1-C is recommended for registration now**. For completeness, `python crucible6/scripts/l1c_register.py --level 0 --learner ppo_rnn` prints the entry for the easiest level (declared curriculum level 0; Track A; L1-A2 metric, rule and evaluator-only sealing; 5 seeds x 20M agent-steps; `l1_run.py --level 0 --train-only`), marked NOT RECOMMENDED; copy at `/workspace/crucible6-runs/ladder/proposed_registry_entry_L1C_L0.json`. It should be registered only after a learner/signal variant (see next steps) passes a level-0 pilot.

## Artefacts

* code: `env/ladder.py`, `env/pool.py:build_selected`, `scripts/{ladder_pools,ladder_runs.sh,ladder_sanity,ladder_report,l1c_register,l1_world_diagnostics}.py`, `l1_run.py --level`
* runs: `/workspace/crucible6-runs/ladder/L{0,1,2}-{ppo_rnn,ppo_rnd}-s0/` (manifest, curves, checkpoints, eval npz, SHA256SUMS); level 3 = `/workspace/crucible6-runs/l1/pilot2b-*` and `pilotB-rnd-int1-s0-*` (eval_v2)
* `/workspace/crucible6-runs/ladder/{report.json, trackD_L*.json, sanity.json, sanity_E.json}`

