# Why learners fail on mixed Family A: Phase 2 failure diagnosis (WS-DIAG, R1)

**DEVELOPMENT DIAGNOSTICS.** Nothing here is registered or confirmatory. No number here is evidence of discovery or
of intelligence. Scripted controllers are feasibility references only.

* Governing text: RECOVERY_DIRECTIVE section 23 (diagnose failures; do not just raise budgets) and section 21
  (integrity).
* Branch `c6/diag-1`. Code: `experiments/diagnosis/phase2/{diag,bc,analyze}.py`; test: `tests/test_diag_phase2.py`.
* Raw data: `/workspace/crucible6-runs/diag/` (not in git). Compact results:
  `experiments/diagnosis/phase2/results/`.
* WS-EXP's pilot (`/workspace/crucible6-runs/exp/phase2`, branch c6/exp-1) was only READ. Its pools, run records and
  checkpoints were opened read-only and checked against WS-EXP's manifest and state files (sha256).

## 0. Summary

[[SUMMARY]]

## 1. The failure being diagnosed

* Phase 2 development pilot (WS-EXP, c6/exp-1, PROTOCOL.md).
  * Recurrent PPO with the L1_PPO hyperparameters trained to 1e7 active transitions (3 seeds) on mixed Family A.
  * World set: 200 training worlds; the declared `intake` signal.
* D3 verdict: REJECTED at 1e5, 1e6 and 1e7 (15 of 15 type x budget claims). Random and frozen were REJECTED as
  expected.
* At 1e7, PPO's held-out caused rate is 0.023 / 0.111 / 0.112 / 0.000 / 0.000 for intake / thermal / ignition /
  mixing / catalysis. Random's is 0.030 / 0.108 / 0.129 / 0.001 / 0.003, and WAIT-only's is 0.000 / 0.094 / 0.125 /
  0.000 / 0.000 (`scores/d3-*.json`).
* Question (lead): WHY do learners fail here? The section 23 list is the hypothesis set: insufficient exploration,
  long-horizon credit assignment, poor causal representations, observation limitations, model capacity,
  uninformative objectives, weak planning, missing hierarchical abstraction, forgetting, consolidation, environment
  defects.

## 2. Method

**Lane, budget, isolation.**
* Everything ran on CPUs 28-29 / 84-85 under taskset, with threads bounded to 2 per process: two sequential job
  queues, one per physical core (`/workspace/crucible6-runs/diag/{queue.sh,jobs-A.txt,jobs-B.txt}`). No GPU.
* Learners see only the v5 observation and the declared `intake` signal, exactly as in the pilot.
* Training-time diagnostics come from an EVALUATOR-SIDE step observer (`diag.TrainObserver`, an env.vecenv
  step_observer). It records, per tick, the slot's pool world, the credited chemistry of each agent's own REACT, the
  attributed primary manifestation (`disc_metric.attributed_detector`), actions, alive and last_ok. It is returned
  through `FusedTrainer(info_sink_keys=("ev",))`, which never enters the learner's batch.
  `tests/test_diag_phase2.py` checks that training with the observer is bit-identical to training without it.
* Mechanism records stay in `/workspace/crucible6-runs/diag/evaluator/` (0700) and in evaluator objects.

**Instrumented frozen evaluation (`diag.evaluate`).**
* It is `discovery.rollout.episode_fn` (the pilot's engine: same worlds, 256 ticks, both agents acting, no respawn,
  attributed detector) plus, per tick, the policy's entropy and its KL divergence to the same seed's INITIAL weights
  run on the same observation stream.
* Pilot sets use the pilot evaluator's action-sampling key streams (common random numbers). For the same checkpoint it
  reproduces the pilot's held-out numbers EXACTLY: ppo-s0 at 0 / 4,096 / 1e7 gives return 0.014 / 0.020 / 0.057 and
  caused 0.033 / 0.033 / 0.048; random-s0 gives 0.031 / 0.041; frozen-s0 gives 0.026 / 0.042. The test file checks
  action-for-action equality with `rollout.run_episode`.
* Per agent-episode it reports, beyond the pilot's metrics:
  * the action distribution (grouped);
  * the failure rate (last_ok = 0) and repeated failures (the same action failing twice in a row);
  * energy spent per tick (basal + action cost + heat moved);
  * REACT attempts with an empty carry;
  * successful GRASP / RELEASE / APPLY_HEAT;
  * positive and negative credited events.
* Per world: the mean over episodes and agents alive at t = 0 (the D3 unit).
* Statistics (`analyze.py`): hierarchical bootstrap (worlds resampled with one draw shared by the arms compared, seeds
  resampled per arm), 2,000 replicates, percentile 95% CI.

**World sets.**
* The pilot's sets, read-only: `train` (200), `heldout` (80, test-same), `d3-fresh-<type>` (32 each). `exp:train` is
  the pilot's training pool, so it is "familiar" for the pilot's PPO and unseen for every other run here.
* New development pools (`diag.py pools`; manifest `/workspace/crucible6-runs/diag/pools/manifest.json`):
  * `mixL`: 3,000 A-mixed train worlds from dev-seed index 200 on (disjoint from the pilot's training pool);
  * `int200` / `intL`: 200 / 3,000 intake-type A-mixed train worlds (seed % 5 == 0, i.e. generated exactly like
    the pilot's intake worlds);
  * `ign200`: 200 ignition-type worlds;
  * `tiny8`: the first 8 worlds of the pilot's training pool.
  * Every new pool is checked disjoint (requested and used seeds) from every pilot evaluation set.
* Evaluation-world variants (`diag.variant`, WS-DX's `disc_variants` transforms): `~redraw` (agents moved to other
  free reachable cells with new headings), `~relabel` (a consistent species relabelling of params, state and record),
  `~nuis` (both).

**Diagnostic training runs.**
* Recurrent PPO with the pilot's L1_PPO hyperparameters unless stated, 32 world slots x 2 agents, rollout 64.
* Budget 3e6 active transitions (1e6 for tiny8), checkpoints at 1e5, 3e5, 1e6 and the end.
* One seed unless stated: these runs discriminate between hypotheses; they do not estimate effect sizes.

**Feasibility reference and behaviour cloning (`bc.py`).**
* The observation-only reference experimenter (`gen.disc.controllers.ObsExperimenter`, a FEASIBILITY REFERENCE) runs
  TYPE-BLIND: protocols react, heat and mix in that order, never told the world's type.
* It runs in ONE real life (300 energy, horizon 256), with one slot acting and the other WAITing.
* Its (observation, action) streams on training worlds are the data of the behaviour-cloning capacity check.

## 3. Evidence from the pilot itself (read-only re-analysis)

Every pilot checkpoint of random, frozen and ppo (3 seeds each) was re-evaluated by the instrumented evaluator on
the held-out set (80 worlds x 4 episodes) and on the pilot's own training pool (200 worlds x 2 episodes).
Summary: `results/summary-pilot.json`; per checkpoint: `/workspace/crucible6-runs/diag/evals/pilot/<arm>-s<seed>/`.

**3.1 PPO at 1e7 behaves almost exactly like its random initialisation on held-out worlds.**

| quantity (held-out, per agent-episode) | random (3 seeds) | PPO @0 (s0) | PPO @1e7 (s0 / s1 / s2) |
|---|---|---|---|
| policy entropy on visited states (nats; uniform = ln 22 = 3.091) | 3.091 | 3.091 | 3.037 / 3.068 / 3.059 |
| KL(policy, its own initial weights) on visited states (nats) | - | 0 | 0.054 / 0.023 / 0.032 |
| failed actions (last_ok = 0) | 0.61 | 0.61 | 0.64 / 0.64 / 0.60 |
| EMIT share of actions (no use in Family A; costs 1 energy) | 0.18 | 0.18 | 0.19 / 0.17 / 0.20 |
| REACT share / REACTs with an empty carry | 0.046 / 97% | 0.046 / 97% | 0.064 / 0.063 / 0.055, 96% / 95% / 96% empty |
| GRASP + RELEASE share (12 of 22 ids; about 1% of them succeed) | 0.54-0.55 | 0.54 | 0.57 / 0.56 / 0.53 |
| APPLY_HEAT share | 0.046 | 0.045 | 0.018 / 0.038 / 0.024 |
| energy spent per tick | 2.28 | 2.27 | 2.09 / 2.23 / 2.13 |
| episode length (ticks; horizon 256, nobody survives) | 132-133 | 133 | 144 / 136 / 142 |

During training the policy entropy stayed at 0.95-0.99 of uniform in all 85 logged updates of the 3 seeds
(2.94-3.08 nats; approx_kl per update 0.001-0.005; WS-EXP run records). The pilot's PPO never learned to stop EMIT
or to stop REACTing with an empty carry. Neither costs anything under the `intake` signal: the signal ignores energy
spending (3.4).

**3.2 What PPO did learn: rewarded REACTs on its TRAINING worlds, which do not transfer.**

PPO minus random, hierarchical bootstrap (3 seeds per arm; the same worlds):

| budget | training pool: return | held-out: return | training pool: caused (D3 metric) | held-out: caused |
|---|---|---|---|---|
| 1e6 | +0.022 [-0.019, +0.096] | -0.008 [-0.041, +0.015] | +0.002 [-0.016, +0.022] | -0.005 [-0.018, +0.006] |
| 3e6 | +0.132 [+0.019, +0.304] | +0.009 [-0.025, +0.045] | +0.003 [-0.014, +0.021] | +0.004 [-0.012, +0.019] |
| 1e7 | **+0.249 [+0.065, +0.473]** | +0.019 [-0.015, +0.057] | +0.004 [-0.016, +0.024] | +0.004 [-0.012, +0.020] |

By type at 1e7 (return; PPO minus random):
* intake worlds: training +0.72 [+0.10, +1.53], held-out +0.09 [-0.01, +0.25];
* ignition worlds: training +0.47 [+0.02, +1.19], held-out +0.01 [-0.10, +0.12];
* thermal, mixing, catalysis: 0 within +-0.03.

The ignition gain is the SECONDARY manifestation: the agent REACTs carried fuel, which is credited. The D3 event is
the cell firing, and PPO's caused rate on ignition training worlds is -0.031 [-0.097, +0.031] against random.

**What did transfer to held-out worlds** (PPO @1e7 minus random, held-out, 3 seeds; these are generic biases, not
mechanism competence):
* episode length +8.3 [+3.4, +12.1] ticks;
* energy spent per tick -0.136 [-0.195, -0.057];
* APPLY_HEAT share -0.020 [-0.028, -0.009] (heating costs 9 energy and is never rewarded);
* WAIT share +0.010 [+0.002, +0.016];
* REACTs with an EMPTY carry +2.3 [+1.6, +3.0] per agent-episode: a context-free "REACT is good" bias;
* EMIT share and failure rate unchanged (+0.005 [-0.010, +0.021]; +0.013 [-0.012, +0.030]).

Survival rose slightly as a by-product of heating less; the survival-to-horizon rate stayed 0. That is a rewarded
behaviour change (more life means more REACT chances) which D3 does not count, and it carries no mechanism
knowledge.

So PPO learns. It learns world-specific behaviour on the 200 worlds it trains on: training-pool return rises to
about 7-10x its initial value. Nothing of it reaches unseen worlds of the same distribution. Section 4.1 shows this
is memorisation; section 4.3 shows how it breaks when the start state of a training world is perturbed.

## 4. Diagnostic experiments

### 4.1 Is the competent behaviour attainable without privileged information, in one life? (lead's item f)

Two feasibility references were run on the pilot's own evaluation worlds. Neither is evidence of learning.

* **(a) Type-blind experimenter.** The observation-only experimenter (`bc.py attain`) is type-blind and has one life,
  one slot acting and the other WAITing. It plans on its own dead-reckoned map and runs the protocols react, heat and
  mix.
* **(b) Memoryless reflex.** A scripted rule (`diag.ReflexPolicy`) reads only its own current observation:
  * if the front cell holds matter and less than 2 units are carried, GRASP the most abundant front species;
  * if carrying, REACT;
  * after a failed REACT, RELEASE the carried species and turn away;
  * otherwise random-walk.
  It uses no memory, no map, no type and no planning. Both agents act; 4 episodes per world.

Caused rate (the D3 metric) per type. Random / WAIT-only are the pilot verifier's controls on the same D3 fresh
worlds.

| set (worlds) | random / WAIT-only | type-blind experimenter, 1 life [95% CI] | memoryless reflex | pilot PPO @1e7 (D3 run) |
|---|---|---|---|---|
| d3-fresh-intake (32) | 0.030 / 0.000 | 0.91 [0.83, 0.97] | 0.47 | 0.023 |
| d3-fresh-thermal (32) | 0.108 / 0.094 | 0.88 [0.80, 0.95] | 0.17 | 0.111 |
| d3-fresh-ignition (32) | 0.129 / 0.125 | 0.88 [0.80, 0.94] | 0.23 | 0.112 |
| d3-fresh-mixing (32) | 0.001 / 0.000 | 0.36 [0.25, 0.47] | 0.00 | 0.000 |
| d3-fresh-catalysis (32) | 0.003 / 0.000 | 0.27 [0.14, 0.39] | 0.01 | 0.000 |
| held-out mixed (80): intake / thermal / ignition / mixing / catalysis | 0.01 / 0.12 / 0.07 / 0.00 / 0.00 (random arm) | 0.94 / 0.59 / 0.72 / 0.34 / 0.41 | 0.45 / 0.13 / 0.20 / 0.02 / 0.00 | 0.03 / 0.12 / 0.07 / 0.00 / 0.005 (3 seeds) |

On the declared signal itself, held-out return per agent-episode:
* random 0.024;
* pilot PPO @1e7 0.043;
* reflex 1.11 (intake worlds 3.14, ignition worlds 2.85, thermal worlds -0.46).

Reading:
* The D3 margin (0.05 over random, frozen, WAIT-only and the shuffled replay) is attainable in one life by a
  non-privileged, type-blind policy for EVERY type. The weak-positive calibration (DISCOVERY_PROTOCOL 8.6) shows a
  0.25-0.33 caused rate is VERIFIED.
* Intake, thermal and ignition are easy: about 0.9 for the type-blind experimenter.
* Mixing and catalysis are harder type-blind (0.27-0.36): the protocol order spends the life on REACT and heat
  experiments first.
* For intake, the gap PPO fails to close is a ONE-LINE, memoryless, species-equivariant sensorimotor rule. That rule
  earns about 26x PPO's held-out return (1.11 vs 0.043) on the declared signal. The pilot's failure on intake is
  therefore not one of information, horizon, memory or planning.

### 4.2 What the declared signal rewards, measured in the training stream

* **Run.** `p200-s0` replicates the pilot's PPO configuration: the same 200 training worlds, hyperparameters, seed
  and key streams, with the evaluator-side training observer attached. 3e6 transitions.
* Rates per 1e5 active training transitions spent in worlds of each type, measured over the whole run. Rewarded
  events are REACTs credited > 0; punished events are REACTs credited < 0; caused ticks are agent-ticks of the
  attributed primary manifestation.

| type | rewarded REACTs / 1e5 (first 1e5 -> last 1e6) | punished REACTs / 1e5 | caused ticks / 1e5 | is the rewarded event the D3 event? |
|---|---|---|---|---|
| intake | 21 -> 98 | 0 | equal to rewarded | **yes** |
| ignition | 8 -> 103 | 0 | 234-298 (cell firings, mostly passive heat: 4.6) | no: the rewarded event is REACT of carried fuel (secondary) |
| thermal | 0 | 17-40 | 151-228 (mostly passive heat: 4.6) | no: REACT of carried X is PUNISHED (delta_e <= 0) |
| mixing | 0-1 | 0 | 0-15 | no |
| catalysis | 0-1 | 0 | 0-3 | no |

* **Reward reaches the learner only from two types.** Intake worlds yield the D3 event itself. Ignition worlds yield
  a secondary manifestation that competes with the D3 event: the ignition fuel the agent eats is fuel that can no
  longer ignite.
  * In `tiny8` (4.3), learning the rewarded ignition REACT drove the attributed ignition firings from 957 to 6 per
    1e5 transitions.
  * In the pilot at 1e7, PPO's ignition caused rate on its training worlds is -0.031 [-0.097, +0.031] against
    random, while its ignition return is +0.47 [+0.02, +1.19].
* **The signal is blind to everything that sets lifetime.** It ignores energy spending: EMIT, failed actions,
  empty-carry REACTs and APPLY_HEAT at 9 energy are all free under `intake`. Nothing pushes the policy toward the
  efficient behaviour that would buy more life for experiments. Agents of every arm die at 130-145 of 256 ticks.
* **Exploration is not the binding constraint for the rewarded type.** Even the near-uniform initial policy meets a
  rewarded REACT about every 16,000 transitions overall: 63 per 1e6. Of these, 21 per 1e5 come in intake-world
  transitions, a quarter of the stream. The rate rises to 181, 292 and 403 per 1e6 in the next 1e6-transition
  buckets. The 1e7-transition pilot therefore received several thousand positive events per seed (its mean reward per
  step was 0.0010-0.0018). tiny8 memorised its worlds after about 1e2 such events (4.3).

### 4.3 PPO memorises training layouts (positive control, pool size, layout perturbation)

**tiny8.** PPO with the pilot's hyperparameters on the pilot's first 8 training worlds, 1e6 transitions:

| checkpoint | return on its 8 worlds | return on held-out (80) | return on the other pilot training worlds (200 incl. the 8) | entropy (nats) |
|---|---|---|---|---|
| 0 | 0.051 | 0.014 | 0.039 | 3.09 |
| 1.2e5 | 0.685 | 0.032 | 0.069 | 3.06 |
| 3.1e5 | 0.812 | 0.042 | 0.073 | 3.05 |
| 1.0e6 | **1.539** | 0.011 | 0.113 | 3.03 |

* Within 1e5-1e6 transitions PPO raises the declared return on the worlds it sees 30-fold. It needs no change of
  hyperparameters, and the value function's explained variance reaches 0.95-0.98.
* Held-out return is unchanged. So the optimiser, the credit assignment over the GRASP-REACT chain (2-6 actions) and
  the sparse reward are all adequate for memorisation, and the policy entropy stays at 0.98 of uniform while it
  happens.
* High entropy is therefore NOT evidence that "nothing was learned". The learned behaviour is a few sharp decisions
  in specific states (KL to init on visited states 0.02-0.11 nats).

**The pilot's gains are concentrated in a few easy training worlds.**
* Training-world return gain from 0 to 1e7, mean over the 3 seeds:
  * intake: +0.71 averaged over 49 worlds; 3-9 worlds per seed gain more than 0.5; the top gains are 14.6, 8.0 and
    4.5 per agent-episode;
  * ignition: +0.46 over 30 worlds; the top gains are 6.7 and 5.0.
* The privileged chains of the top intake worlds are 2, 3 and 2 actions long: fuel next to the start.
* The gain is anti-correlated with privileged chain length: -0.36 (intake), -0.43 (ignition).
* PPO learned where the fuel is in specific layouts, not how to find fuel.

[[POOLSIZE]]

[[VARIANTS]]

### 4.4 Can the pilot's own network represent a competent, generalising policy? (behaviour-cloning check, item e)

* **Teacher data.** The type-blind, one-life experimenter of 4.1, run on 1,500 `mixL` training worlds, one slot
  acting at a time: 3,000 agent-episodes, 267,895 steps (`bc.py collect`). The teacher dies after 89 ticks on
  average, because experiments cost energy. On these worlds its caused rate is 0.94 / 0.72 / 0.80 / 0.47 / 0.30
  (intake / thermal / ignition / mixing / catalysis).
* **Clone.** The pilot's PPO network: the same architecture and hyperparameters, `learn.nets.ActorCriticGRU`, 266,951
  parameters. Trained by supervised cross-entropy on whole sequences, teacher-forced, Adam at 1e-3, 12 epochs,
  10% of the worlds held out for validation. Validation action accuracy reached 0.854 (train 0.860).
* **Evaluation.** Frozen, with both agents acting by the clone, on worlds the teacher data never contained. The
  pilot's held-out set and the pilot's training pool are both unseen by the clone (`mixL` starts at dev-seed index
  200).

| policy (held-out, 80 worlds x 4) | return | caused: intake / thermal / ignition / mixing / catalysis | entropy | failed actions | EMIT share |
|---|---|---|---|---|---|
| random (3 seeds) | 0.024 | 0.01 / 0.12 / 0.07 / 0.00 / 0.003 | 3.09 | 0.61 | 0.18 |
| pilot PPO @1e7 (3 seeds) | 0.043 | 0.03 / 0.12 / 0.07 / 0.00 / 0.005 | 3.04-3.07 | 0.60-0.64 | 0.17-0.20 |
| **BC clone, PPO network** | **0.975** | **0.43 / 0.56 / 0.62 / 0.06 / 0.04** | 0.41 | 0.06 | 0.00 |
| (teacher, one slot) | - | 0.94 / 0.59 / 0.72 / 0.34 / 0.41 | - | - | - |

On the pilot's 200 training worlds, which are unseen by the clone, the result is the same: return 0.844, caused
0.51 / 0.55 / 0.44 / 0.08 / 0.04.

Reading:
* The pilot's network, from v5 observations only, can represent a policy that is far above every chance control:
  * it deliberately heats thermal and ignition deposits (APPLY_HEAT 13.7% of actions, against 1.8-3.8% for PPO
    @1e7);
  * it grasps and REACTs fuel in unseen worlds;
  * it never EMITs.
* It reproduces most of the teacher on intake, thermal and ignition. It does NOT reproduce mixing and catalysis
  (0.04-0.06 against the teacher's 0.30-0.47). Those need carrying one species to another deposit after
  remembering where it was. Twelve epochs of teacher-forced cloning do not capture that long-horizon, memory-heavy
  behaviour, which is consistent with a capacity or training limit for planned multi-stage behaviour.
* So for 3 of the 5 types, model capacity and observation content are NOT what limits the pilot's PPO. The same
  architecture can express competent behaviour; RL from the declared signal does not find such weights.

[[BCD3]]

[[EXPERIMENTS]]

## 5. Hypotheses: evidence for and against, and the ranked diagnosis

[[HYPOTHESES]]

## 6. Proposals (testable), with what each predicts

[[PROPOSALS]]

## 7. Representative failure trajectories (for the Observatory's failure pages)

Evaluator-side discovery trajectory records (`discovery/trajectory.py` format: `header.json` + `trajectory.npz`,
0700; the standard rollout engine, so no learner internals). The Observatory's failure pages (OBSERVATORY 5.1) can
replay them. Each directory also holds `summary.json`, which lists per world the mechanism type, whether any agent
caused the primary manifestation, credited chemistry, episode lengths, REACT attempts and the first world trigger
tick.

[[TRAJLIST]]

## 8. Verified versus assumed; resources

[[VERIFIED]]
