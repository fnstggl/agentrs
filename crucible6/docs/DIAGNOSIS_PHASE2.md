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

**PPO's D3 rejection on mixed Family A has two different causes, split by mechanism type. Neither is an
environment defect, and for neither does the evidence point to budget as the missing ingredient.**

1. **Thermal, ignition, mixing, catalysis: the objective (H1).** The declared `intake` signal cannot reward these
   D3 events:
   * a REACT of thermal fuel is PUNISHED;
   * ignition, mixing and catalysis cell events are never credited;
   * ignition's one credited behaviour (REACT of carried fuel) CONSUMES the fuel that could ignite. In the tiny8 run,
     learning it cut attributed ignition firings 150-fold (957 -> 6 per 1e5).
   A reward-maximiser is not expected to pass these four claims at any budget. PROTOCOL 3 anticipated this; the
   data confirm it.
2. **Intake, the one rewarded type: PPO memorises, it does not abstract (H2).** What the pilot's PPO learned in 1e7
   transitions is routes from known start poses on its 200 training worlds:
   * training-pool return rose by +0.249 [+0.065, +0.473] over random, held-out by only +0.019 [-0.015, +0.057];
   * moving the agents to another start cell of the SAME worlds erases the whole gain: +0.005 [-0.033, +0.035];
   * with 3,000 training worlds, or 3,000 intake-only worlds, PPO learns nothing at all in 3e6 transitions.
   The reasons it fails to abstract are NOT the usual suspects:
   * exploration: 60-400 rewarded events per 1e6 transitions;
   * credit assignment: 5-16 tick spans, and an 8-world run learns the chain in 1e5;
   * observation: a type-blind observation-only experimenter reaches 0.27-0.91 caused in one life;
   * capacity: the pilot's own network, behaviour-cloned from that experimenter, reaches 0.48 / 0.61 / 0.58 caused
     on intake / thermal / ignition fresh worlds against chance 0.03 / 0.11 / 0.13. A memoryless one-line reflex
     earns 26x PPO's held-out return.
   It is a learning-efficiency / inductive-bias failure of model-free RL from this sparse, world-dependent signal.
3. **Environment.** No blocking defect. One METRIC defect: metabolic heat triggers thermal / ignition firings that are
   attributed to agents (WAIT-only 0.094 / 0.125 = random 0.108 / 0.129). This makes the heat-type chance baseline
   about 0.1 and lowers D3 power. Proposal E1.
4. **Attainability (item f).** A non-privileged, type-blind policy in one life clears the D3 margin on every type.

**Tests of fixes (4.7; development, one to three seeds each, 3e6 or 2e6 transitions):**
* Entropy 0.01 from scratch (2 seeds intake-only, 1 mixed) and a species-equivariant network (3 configurations) do
  NOT make held-out intake learnable: d3-fresh-intake caused stays within +-0.02 of random. One weak, unreplicated
  held-out gain appears for the equivariant net in mixed worlds.
* Starting PPO from a behaviour clone of the experimenter separates the two causes:
  * the declared signal unlearns the competent heating within about 1e5 transitions in 3 / 3 runs: thermal /
    ignition caused fall from 0.49-0.60 to chance. That is H1, directly;
  * with entropy 0.01 the same RL then IMPROVES intake on unseen worlds to 0.84 caused (return x6, about 150x the
    pilot PPO's);
  * with 0.05 the entropy bonus re-randomises the policy and intake erodes (2 / 2 seeds).
* So the declared signal can refine a generalising intake policy. Model-free PPO from scratch does not reach that
  basin from about 1e3-1e4 rewarded events, and the entropy bonus of 0.05 is mismatched to this signal.

Ranked classification (section 5) and testable proposals (section 6). In priority order:
* **objective:** an own-effect or experimentation objective for the non-intake types (O1 / O2);
* **learner:** reach the competent basin without demonstrations, through a curriculum (E3). BC -> PPO shows that RL
  at entropy 0.01 refines intake from there. Use entropy 0.01 (L3). The equivariant bias (L1) did not help within
  3e6;
* **protocol:** heat-type attribution (E1); fresh-world training pools with a reported training / held-out gap (E2).

## 1. The failure being diagnosed

* Phase 2 development pilot (WS-EXP, c6/exp-1, PROTOCOL.md).
  * Recurrent PPO with the L1_PPO hyperparameters trained to 1e7 active transitions (3 seeds) on mixed Family A.
  * World set: 200 training worlds; the declared `intake` signal.
* D3 verdict: REJECTED at 1e5, 1e6 and 1e7 (15 of 15 type x budget claims). Random and frozen were REJECTED as
  expected.
* On the verifier's fresh D3 worlds at 1e7, PPO's caused rate is 0.023 / 0.111 / 0.112 / 0.000 / 0.000 for
  intake / thermal / ignition / mixing / catalysis. Random's is 0.030 / 0.108 / 0.129 / 0.001 / 0.003, and
  WAIT-only's is 0.000 / 0.094 / 0.125 / 0.000 / 0.000 (`scores/d3-*.json`).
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
  * `intL`: 3,000 intake-type A-mixed train worlds (seed % 5 == 0, i.e. generated exactly like the pilot's intake
    worlds); `int200` (its first 200) was built but not used;
  * `ign200`: 200 ignition-type worlds (built, not used);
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
| EMIT share of actions (serves no Family A mechanism; costs 1 energy) | 0.18 | 0.18 | 0.19 / 0.17 / 0.20 |
| REACT share / REACTs with an empty carry | 0.046 / 97% | 0.046 / 97% | 0.064 / 0.063 / 0.055, 96% / 95% / 96% empty |
| GRASP + RELEASE share (12 of 22 ids; about 1% of them succeed) | 0.54-0.55 | 0.54 | 0.57 / 0.56 / 0.53 |
| APPLY_HEAT share | 0.046 | 0.045 | 0.018 / 0.038 / 0.024 |
| energy spent per tick | 2.28 | 2.27 | 2.09 / 2.23 / 2.13 |
| episode length (ticks; horizon 256, nobody survives) | 132-133 | 133 | 144 / 136 / 142 |

During training the policy entropy stayed at 0.95-0.99 of uniform in all 85 logged updates of the 3 seeds
(2.94-3.08 nats; approx_kl per update 0.001-0.005; WS-EXP run records). The pilot's PPO never learned to stop EMIT
or to stop REACTing with an empty carry. Neither costs anything under the `intake` signal: the signal ignores energy
spending (4.2).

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
about 7-10x its initial value. Nothing of it reaches unseen worlds of the same distribution. Sections 4.3 and 4.5 show this
is memorisation, and 4.3 shows that it vanishes when the start state of a training world is perturbed.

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

### 4.3 PPO memorises training layouts (positive control, where the gains are, layout perturbation)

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

**What exactly was memorised: perturbing the start state of the pilot's own training worlds.** The pilot's
checkpoints at 0 and 1e7 (3 seeds) were evaluated on the 200 training worlds, unchanged and under two evaluator-side
transforms (`diag.variant`):
* `~redraw`: both agents start on other free, reachable cells with new headings. Layout, deposits and law are
  unchanged.
* `~relabel`: a consistent permutation of species ids in params, state and record. Positions, layout and law are
  unchanged; only which channel / GRASP id a species has changes.

Return per agent-episode; hierarchical bootstrap over worlds and the 3 seeds:

| training worlds | PPO @0 | PPO @1e7 | gain (1e7 minus 0) [95% CI] | intake worlds: gain | ignition worlds: gain |
|---|---|---|---|---|---|
| unchanged | 0.035 | 0.281 | **+0.245 [+0.067, +0.477]** | +0.71 [+0.09, +1.53] | +0.46 [+0.01, +1.17] |
| `~redraw` (agents start elsewhere) | 0.030 | 0.035 | **+0.005 [-0.033, +0.035]** | -0.00 [-0.14, +0.10] | +0.03 [-0.09, +0.13] |
| `~relabel` (species ids permuted) | 0.048 | 0.222 | **+0.174 [+0.031, +0.360]** | +0.56 [+0.05, +1.25] | +0.25 [-0.04, +0.78] |

Reading:
* The whole learned gain disappears when the agents merely start on another cell of the SAME world. What PPO
  learned is tied to the start pose: a route from a known start to a known fuel deposit.
* About 70% of the gain survives a relabelling of species ids. So the final "grasp what is in front, then REACT" step
  is executed from the observed matter channel, not from a memorised GRASP id. The species-specific mapping is
  partly learned, but only inside memorised contexts.
* PPO did not learn the part that transfers: finding fuel from an arbitrary position (search), and trying the
  species in front. The memoryless reflex does exactly that with a random walk and earns 1.11 on held-out worlds.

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

The same clone on the verifier's D3 fresh worlds (32 per type x 4 episodes, both agents acting), against the pilot
verifier's chance controls on those worlds (random / WAIT-only):

| type | clone caused | random / WAIT-only | clone minus the larger control |
|---|---|---|---|
| intake | 0.477 | 0.030 / 0.000 | +0.45 |
| thermal | 0.605 | 0.108 / 0.094 | +0.50 |
| ignition | 0.578 | 0.129 / 0.125 | +0.45 |
| mixing | 0.066 | 0.001 / 0.000 | +0.065 |
| catalysis | 0.023 | 0.003 / 0.000 | +0.02 |

This is not a D3 verdict: the clone was not run through the verifier, and it is a cloned reference, never a
discovery. It shows that the D3 reproducibility margin is within reach of the pilot's network for intake, thermal
and ignition by a factor of about 9.

### 4.5 Remove memorisation, remove dilution: does PPO then learn the generalising rule?

* Same PPO configuration as the pilot (L1_PPO hyperparameters, 32 x 2 actors) and 3e6 transitions, one seed each.
* Only the training pool changes:
  * `mixL`: 3,000 mixed worlds, each seen about 3-4 times in 3e6 transitions;
  * `intL`: 3,000 intake-only worlds, so every world rewards the same kind of event;
  * `p200`: the pilot's 200 worlds (pilot replica);
  * `tiny8`: 8 worlds.
* "Rewarded / 1e5" is the training stream's rewarded REACT rate in intake and ignition worlds, first 1e5 transitions
  -> last 1e6. "Familiar" is the run's own training worlds (200 of them for the large pools).

| run (pool) | rewarded / 1e5 intake; ignition | familiar return 0 -> end | held-out return 0 -> end | intake caused: d3-fresh-intake (32 x 4) 0 -> end | value-function EV (end) |
|---|---|---|---|---|---|
| tiny8 (8) | 35 -> 686; 78 -> 1441 | 0.051 -> **1.539** | 0.014 -> 0.011 | - | +0.98 |
| p200 (pilot's 200) | 21 -> 98; 8 -> 103 | 0.039 -> **0.181** | 0.014 -> 0.065 | - | +0.20 |
| mixL (3,000 mixed) | 21 -> 25; 26 -> 22 | 0.032 -> 0.033 | 0.014 -> 0.004 | - | -0.30 |
| intL (3,000 intake-only) | 23 -> 27; - | 0.062 -> 0.104 | 0.014 -> 0.026 | 0.004 -> 0.027 (random 0.030) | -0.19 |

Reading:
* The pilot's measurable learning was memorisation, and memorisation needs a small pool:
  * with 3,000 worlds PPO improves NOTHING in 3e6 transitions, not even on the worlds it trains on;
  * with 200 it improves only on its own worlds;
  * with 8 it improves fast.
* Removing dilution does not help. With every training world an intake world, the rewarded event is the same in
  every episode and 4 times as frequent, and PPO still learns nothing that transfers (d3-fresh-intake 0.027 against
  random 0.030). The pilot's failure on intake is not caused by the mixture of types.
* Earlier "PPO learns A-intake" readings are training-pool measures on 256 worlds and are consistent with this
  memorisation (WM_LEARNERS 3.1: 5.9 against 1.1 at 2M, no held-out measure). L1-C's held-out PASS used level-0
  worlds (deposit fraction 0.35), 50M steps and lr annealing. Neither contradicts the result here.
* The value function never explains the return on large pools (EV below 0 throughout). The critic cannot predict
  when a REACT will pay, which is what the competent policy has to know.
* Together with 4.3 and 4.4: PPO with this network and these hyperparameters does not acquire the world-invariant
  intake rule from about 1e3-1e4 rewarded events. The rule is one the network can represent (BC) and one a
  memoryless reflex implements. This is a learning-efficiency / inductive-bias failure (H2). Whether it is the
  entropy setting, the architecture's lack of species-equivariance, or simply budget is tested in 4.7.

### 4.6 Credit-assignment span and within-episode exploitation (`diag.py delays`; pilot checkpoints @1e7 and random)

* **Credit span.** For every rewarded REACT, count the ticks since the agent's carry last became non-empty (its
  first GRASP of the load). Median 5-16 ticks, p90 22-50, over the 3 PPO seeds and random, held-out and training
  worlds. GAE with gamma 0.99 and lambda 0.95 has a credit half-life of about 11 steps, and tiny8 shows the chain is
  learned within 1e5 transitions. Long-horizon credit assignment is not the bottleneck for the rewarded event.
* **Heat types.** On held-out worlds the attributed thermal / ignition firings come a median 27-107 ticks after the
  agent's first APPLY_HEAT, and 10-21 attributed firing ticks per seed come with no heating at all. These are
  metabolic-heat events (H11).
* **Within-episode exploitation.** P(a second rewarded REACT | a first one) and P(the next successful GRASP is the
  same species as before a rewarded REACT):
  * on its TRAINING worlds: 0.56-0.85 and 0.65-0.75 for PPO @1e7 (memorised loops);
  * on held-out worlds: PPO earns only 1-7 rewarded REACTs per seed, too few to estimate. Random: 0 of 2-5.
* PPO has no measurable in-context exploitation on unseen worlds, because it rarely gets a first success there.

### 4.7 Learner-side and objective-side tests of the diagnosis

One learner seed per configuration unless stated (development). "Final minus initial" pairs the run's last checkpoint with its own initial weights on
the same worlds, with the world bootstrap. Random is the pilot's random arm (3 seeds, same worlds; for
`d3-fresh-intake`, `evals/pilot-d3/`). Table: `results/summary-fixes.json`.

**(a) Entropy coefficient 0.01 (proposal L3; `intL-e01-s0/s1`, `mixL-e01-s0`, 3e6 each).**

| run | policy entropy (training, end) | training-stream rewarded intake / 1e5 (start -> end) | d3-fresh-intake caused: final (init) | final minus random [95% CI] | held-out return: final (init) |
|---|---|---|---|---|---|
| intL (ent 0.05, reference) | 2.95 | 23 -> 27 | 0.027 (0.004) | -0.001 [-0.026, +0.020] | 0.026 (0.014) |
| intL-e01-s0 | 2.53 | 24 -> 39-47 | 0.027 (0.004) | -0.001 [-0.039, +0.044] | 0.075 (0.014) |
| intL-e01-s1 | 2.48 | 6 -> 25-31 | 0.012 (0.016) | -0.017 [-0.039, +0.004] | 0.036 (0.041) |
| mixL-e01-s0 | 2.61 | 0 -> 25 (intake worlds) | - | held-out intake caused +0.013 [-0.005, +0.036] | 0.018 (0.014) |

* Lowering the entropy bonus lets the policy commit (entropy 2.3-2.6 instead of 2.95-3.0).
* With intake-only worlds, the training-stream reward rate rises by about 1.5x, and the d3-fresh-intake return rises
  (0.280 and 0.211 against 0.143 at 0.05). But the caused rate on unseen worlds does not move in either seed.
* In mixed worlds, the first thing the committed policy learns is to stop REACTing:
  * punished thermal REACTs fall from about 20 to 5-7 per 1e5;
  * intake events fall from 21 to 0-10 per 1e5 at the same time;
  * held-out thermal caused falls to 0.047 against random 0.117 (-0.070 [-0.117, -0.026]).
  The sign conflict of REACT across types (WM_LEARNERS 2.1 found the same on L0) is visible as soon as the policy can
  move.

**(b) Species-equivariant network (proposal L1; `eq-intL-s0`, entropy 0.05, 3e6).**
* Training-stream intake rate is flat (24 -> 31-33 per 1e5). d3-fresh-intake caused is 0.023 (init 0.008), final
  minus random -0.005 [-0.033, +0.025]. Held-out intake return is 0.000.
* The inductive bias alone, at the pilot's entropy setting, does not make the rule learnable in 3e6.
* Two more configurations, 3e6 each:
  * `eq-intL-e01-s0` (entropy 0.01, intake-only): d3-fresh-intake caused 0.012 (init 0.008), final minus random
    -0.017 [-0.043, +0.008]. Training-stream intake events FELL from 38 to 8-14 per 1e5 as entropy dropped to 1.9:
    the committed policy settled on something unrewarded.
  * `eq-mixL-s0` (entropy 0.05, mixed): on the held-out set, intake caused +0.055 [+0.016, +0.102] against its init
    and +0.052 [+0.013, +0.099] against random; return +0.069 [+0.014, +0.141]. On the OTHER unseen set (the
    pilot's 200 training worlds, 49 intake worlds x 2 episodes) intake caused is unchanged: +0.000 [-0.036,
    +0.036]. On d3-fresh-intake (32 x 4): caused 0.047 (init 0.008), +0.039 [+0.016, +0.066] against its init but +0.018
    [-0.007, +0.046] against random; return +0.142 [+0.003, +0.325] against random.
* Reading: the equivariant prior does not make the intake rule learnable in 3e6 in 3 configurations. One held-out
  signal in the mixed run is not replicated on a second unseen set and is at most a weak effect; it needs seeds
  before it means anything.

**(c) Behaviour-cloned initialisation, then PPO with the declared signal (proposal L2; `bcrl-mixL-s0`, pilot
hyperparameters, 2e6 on `mixL`).** Held-out, by checkpoint:

| transitions | entropy | APPLY_HEAT share | EMIT share | failed actions | return | intake caused | thermal caused | ignition caused | mixing / catalysis caused |
|---|---|---|---|---|---|---|---|---|---|
| 0 (the clone) | 0.40 | 0.139 | 0.000 | 0.06 | 1.11 | 0.523 | 0.531 | 0.492 | 0.094 / 0.047 |
| 1.1e5 | 2.32 | 0.017 | 0.004 | 0.67 | 1.20 | 0.297 | 0.133 | 0.180 | 0.055 / 0.016 |
| 3.1e5 | 2.63 | 0.004 | 0.159 | 0.56 | 2.25 | 0.516 | 0.180 | 0.195 | 0.109 / 0.062 |
| 1.0e6 | 2.60 | 0.008 | 0.175 | 0.43 | 2.06 | 0.516 | 0.219 | 0.281 | 0.148 / 0.164 |
| 2.0e6 | 2.86 | 0.026 | 0.187 | 0.57 | 1.38 | 0.336 | 0.172 | 0.188 | 0.094 / 0.047 |

Final minus initial (held-out): thermal caused -0.359 [-0.406, -0.312], ignition -0.305 [-0.438, -0.180], intake
-0.188 [-0.352, -0.039]. Return +0.266 [-0.219, +0.790]; intake-world return rose from 2.41 to 4.80 at 3e5 before
falling to 3.25.

* **H1 confirmed directly.** Within 1e5 transitions of RL on the declared signal, the competent but unrewarded
  heating is unlearned (APPLY_HEAT 13.9% -> 1.7%). Thermal / ignition caused rates fall to near chance. Meanwhile
  the rewarded intake behaviour is first exploited: return x2 at 3e5, intake caused kept at 0.52.
* **The entropy bonus 0.05 actively destroys competence (H7).** It drives a sharp policy (0.40 nats) back toward
  uniform (2.86): EMIT returns to 19% of actions, failed actions from 6% to 57%. By 2e6 even the rewarded intake
  competence decays (caused 0.52 -> 0.34; return falls from its 3e5 peak). With weak, sparse advantages the
  entropy term dominates the update wherever reward is absent.
* Mixing / catalysis caused rose transiently (to 0.15 / 0.16 at 1e6). REACT carrying X and Y (or X and C) is credited
  >= 0 there, so those secondary REACTs are rewarded.

**(d) Separating the objective from the entropy bonus: the same clone, PPO with entropy 0.01 (`bcrl-e01-mixL-s0`),
and a second RL seed at 0.05 (`bcrl-mixL-s1`), 2e6 each.** Held-out:

| run | transitions | entropy | APPLY_HEAT | EMIT | return | intake caused | thermal caused | ignition caused |
|---|---|---|---|---|---|---|---|---|
| clone (both runs start here) | 0 | 0.40 | 0.139 | 0.000 | 1.11 | 0.523 | 0.531 | 0.492 |
| ent 0.01, seed 0 | 1.1e5 | 0.86 | 0.001 | 0.000 | 4.38 | 0.742 | 0.109 | 0.117 |
| ent 0.01, seed 0 | 1.0e6 | 1.15 | 0.000 | 0.005 | 6.72 | 0.844 | 0.133 | 0.109 |
| ent 0.01, seed 0 | 2.0e6 | 1.37 | 0.000 | 0.137 | 6.30 | 0.844 | 0.188 | 0.102 |
| ent 0.05, seed 1 | 2.0e6 | 2.92 | 0.040 | 0.190 | 0.66 | 0.273 | 0.250 | 0.242 |

Final minus initial (held-out, world bootstrap):
* ent 0.01: intake caused +0.320 [+0.203, +0.430], return +5.19 [+3.84, +6.64], thermal -0.344 [-0.461, -0.211],
  ignition -0.391 [-0.516, -0.258];
* ent 0.05, seed 1: thermal -0.320 [-0.422, -0.227], ignition -0.359 [-0.469, -0.242], intake -0.117 [-0.258, +0.016].

* **The loss of heating is the OBJECTIVE, not the entropy bonus.** Heating disappears at both settings and with both
  RL seeds: 3 of 3 runs, thermal / ignition caused back to chance within about 1e5 transitions.
* **The erosion of the rewarded behaviour is the ENTROPY BONUS.** At 0.01 the policy stays sharp (0.9-1.4 nats).
  Intake competence then GROWS on unseen worlds: held-out intake caused 0.84, return 6.3-6.7, which is about 150x
  the pilot PPO's held-out return and above the experimenter-derived clone. At 0.05 it decays (2 of 2 seeds).
* So RL on the declared signal can refine and generalise intake competence once the policy is in the right basin.
  What fails from scratch is reaching that basin (H2), not the signal's ability to sustain intake.

## 5. Hypotheses: evidence for and against, and the ranked diagnosis

Each row gives what the hypothesis predicts, the evidence and the verdict. "Pilot" = WS-EXP's runs (read-only);
section numbers refer to this file.

| # | hypothesis (RD section 23) | predicts | evidence | verdict |
|---|---|---|---|---|
| H1 | **Uninformative objective** | the declared signal does not reward the D3 events | `intake` credits only the agent's own REACT. Thermal REACT is PUNISHED, the ignition / mixing / catalysis primaries are never credited, and ignition's credited REACT consumes the fuel that could ignite (4.2). Training streams: positive events only in intake and ignition worlds (4.2). tiny8: learning the rewarded ignition REACT cut attributed ignition firings from 957 to 6 per 1e5 (4.3). BC -> PPO: starting from a competent clone, RL on the declared signal unlearns the heating within about 1e5 transitions in 3 of 3 runs (both entropy settings, 2 RL seeds). For example thermal caused -0.344 [-0.461, -0.211] and ignition -0.391 [-0.516, -0.258] at entropy 0.01, while held-out intake caused rises +0.320 [+0.203, +0.430] (4.7c, d) | **SUPPORTED: primary cause for thermal, ignition, mixing and catalysis.** By design (PROTOCOL 3 says so), not a learner limitation. A reward-maximiser is not expected to pass these 4 D3 claims at any budget |
| H2 | **Poor causal representation / missing abstraction**: PPO fits layout-specific associations instead of the world-invariant rule ("the species in front may be fuel; try it; repeat what paid") | training-world gains without held-out gains; gains concentrated on easy layouts; gains that vanish when the start state is perturbed; no gain when the pool is too large to memorise | Pilot: training-pool return +0.249 [+0.065, +0.473] against held-out +0.019 [-0.015, +0.057] (3.2). Gains concentrated in 3-9 short-chain worlds (4.3). tiny8: 30x on its own worlds, flat held-out (4.3). intL: with 3,000 intake-only worlds (no memorisation, no dilution) PPO learns NOTHING in 3e6 (4.5). The same network can represent the rule: BC clone 0.48 / 0.61 / 0.58 intake / thermal / ignition caused on fresh worlds (4.4); a memoryless reflex earns 26x PPO's held-out return (4.1). Moving the agents to another start cell of the same training worlds erases the pilot's gain (+0.005 [-0.033, +0.035] against +0.245 [+0.067, +0.477]); relabelling species keeps about 70% of it (4.3) | **SUPPORTED: primary cause for intake** (the one type the signal rewards). It is a learning (sample-efficiency / inductive-bias) failure, not a capacity or information failure |
| H3 | Model capacity | the network cannot express a competent policy | The BC clone with the SAME network expresses one for intake, thermal and ignition (4.4). It does not reproduce mixing / catalysis (0.02-0.07 against the teacher's 0.30-0.47) | **NOT SUPPORTED for intake / thermal / ignition. OPEN for mixing / catalysis** (also consistent with too little cloning data / epochs) |
| H4 | Observation limitations | no observation-only policy succeeds | Type-blind, observation-only experimenter in one life: 0.27-0.91 caused (4.1). A reflex on the current observation alone reaches 0.47 on intake. LEARNABILITY: 152 / 160 worlds observable in one life | **NOT SUPPORTED** |
| H5 | Insufficient exploration | rewarded events too rare to learn from | 63 (initial policy) to 403 rewarded events per 1e6 transitions in training (4.2); tiny8 memorised after about 1e2 events. Random manifests intake every 5.6e3 transitions (LEARNABILITY 6.1). Mixing / catalysis manifest every 5-9e4 under random play, but they are unrewarded (H1). WS-EXP's PPO+ICM arm (3 seeds @1e6; its run records read-only, held-out set, minus random): return -0.021 [-0.056, +0.001], intake caused -0.005 [-0.026, +0.008], thermal caused +0.096 [-0.042, +0.229], ignition -0.031 [-0.112, +0.042]. The curiosity bonus moves behaviour away from intake and (not significantly) toward thermal firings; it does not fix intake | **NOT SUPPORTED for the rewarded type.** Exploration matters for mixing / catalysis only after H1 is addressed |
| H6 | Long-horizon credit assignment | rewards too delayed for gamma 0.99 / lambda 0.95 | Load-to-rewarded-REACT delay: median 5-16 ticks, p90 22-50 (4.6). tiny8 learned the GRASP-REACT chain within 1e5 transitions (4.3) | **NOT SUPPORTED** for intake. The heat types' cause-effect delays (2-11 heats) are moot under H1 |
| H7 | Optimisation configuration (entropy 0.05, no lr annealing) | entropy pins the policy near uniform and blocks learning | Entropy stayed at 0.95-0.99 of uniform for 1e7. But tiny8 memorised at that entropy, and L1-C passed with ent_coef 0.05 at 50M steps on level-0 worlds. ent 0.01 (2 seeds intake-only, 1 mixed, 3e6): the policy commits (entropy 2.3-2.6) and the training reward rate rises about 1.5x, but unseen-world intake caused does not move (4.7a). From a competent clone, ent 0.05 re-randomises the policy (0.40 -> 2.86 nats; EMIT 0 -> 19%; failed actions 6% -> 57%) and erodes even the rewarded competence by 2e6 (4.7c) | **CONTRIBUTING, NOT SUFFICIENT.** 0.05 is mismatched to this sparse signal: it holds the policy near uniform and erodes competence it is given (2 / 2 seeds). At 0.01, RL from a competent start drives held-out intake caused to 0.84 (4.7d). From scratch, 0.01 alone does not produce generalisation in 3e6 (2 seeds) |
| H8 | Weak planning / missing hierarchical abstraction | competent behaviour needs multi-stage plans | Intake needs none: the memoryless reflex reaches 0.47. Mixing / catalysis need carry-to-another-deposit sequences: the planning experimenter reaches 0.27-0.47 there, while the clone (0.02-0.07) and the reflex (0.00) do not | **SUPPORTED as a SECONDARY factor for mixing / catalysis only**, behind H1 |
| H9 | Catastrophic forgetting | performance on earlier-learned worlds lost later | Training is i.i.d. over a fixed pool; there is no task sequence. Within-mix interference was seen: tiny8 intake events fell from 35 to 11 per 1e5 while ignition was being learned, then rose to 686. The pilot's training-pool return is non-monotone | **NOT A CAUSE** of the held-out failure (interference observed, development note) |
| H10 | Inefficient knowledge consolidation | - | PPO has no consolidation stage; CAM-specific | **NOT APPLICABLE** to PPO (CAM arms are WS-EXP's) |
| H11 | Environment defects | something in the world blocks competent behaviour | Nothing blocks it: the worlds are feasible and observable (LEARNABILITY), and the reflex, experimenter and clone all succeed on the same worlds. One METRIC defect: metabolic heat triggers thermal / ignition primaries without any APPLY_HEAT. WAIT-only causes 0.094 / 0.125 on the D3 sets, as high as random (0.108 / 0.129), so the heat-type chance baseline is about 0.1-0.13, not about 0. That lowers D3 power for heat types; it does not explain PPO's failure. Interface note: EMIT (4 of 22 ids) and per-species GRASP / RELEASE (12 of 22, 99% failing) dilute undirected exploration. That is a design property, not a defect | **No blocking defect. One metric / attribution defect** (proposal E1) |

**Ranked diagnosis (evidence-supported).**
1. **H1, uninformative / misaligned objective.** Primary for thermal, ignition, mixing and catalysis (4 of the 5 D3
   claims). It is certain by construction of `intake`, and measured:
   * no positive training signal in those worlds;
   * the rewarded ignition behaviour suppresses the ignition D3 event.
2. **H2, failure to learn a world-invariant representation from RL (memorisation instead of abstraction).**
   Primary for intake:
   * established by tiny8, the pilot's training / held-out gap, the start-pose perturbation and the null result on
     3,000-world pools;
   * information and capacity are ruled out by the reflex and the BC clone.
3. **H7, optimisation configuration (entropy 0.05).** Contributing:
   * it keeps policies near uniform and erodes given competence (BC -> PPO, 2 / 2 seeds);
   * at 0.01 the same RL refines competence to held-out intake caused 0.84.
   It is not sufficient on its own: 0.01 from scratch does not fix intake generalisation in 3e6 (2 seeds).
4. **H8, planning / multi-stage behaviour.** Secondary, for mixing and catalysis only. It becomes binding once H1
   is addressed for those types.
5. **H11, environment.** No blocking defect. The metabolic-heat attribution defect costs D3 power on heat types;
   it does not cause failure.

Not supported by the evidence: H5 (exploration, for the rewarded type), H6 (credit assignment), H4 (observation),
H3 (capacity, except mixing / catalysis, where it is open). Not a cause / not applicable: H9 (forgetting), H10
(consolidation).

## 6. Proposals (testable), with what each predicts

Development proposals. Each is a hypothesis with a prediction that a bounded run can falsify. None is registered;
registrations are the lead's.

**Environment / protocol side**

| id | proposal | why (evidence) | predicts | test |
|---|---|---|---|---|
| E1 | Heat-type attribution: count a thermal / ignition firing as caused by an agent only if that agent APPLY_HEATed the fired cell, or a 4-neighbour, within the last k ticks. Alternatively, report "caused-by-heating" beside "caused" | WAIT-only causes 0.094 / 0.125 on the D3 sets, as often as random (0.108 / 0.129): the chance baseline for heat types is metabolic heat (H11) | WAIT-only and random caused rates on thermal / ignition fall to about 0. The type-blind experimenter's rate falls little (its firings follow its own heating). The BC clone's falls less than random's. Verifier power for heat types rises (margin over about 0 instead of about 0.12) | re-run the WS-DX calibration cases (DISCOVERY_PROTOCOL 8.6) and the pilot's random / WAIT / PPO D3 scoring with the new attribution; the adversary `passive_sitter` must still be caught |
| E2 | Train on procedurally fresh worlds (>= 3,000, or generated on the fly) and always report the training-pool vs held-out gap | 200 worlds let memorisation win (3.2, 4.3) | no layout memorisation; the training-pool and held-out curves coincide. On its own it does NOT produce competence (intL / mixL, 4.5) | standard practice for every later arm; G13 generalisation panel |
| E3 | A staged curriculum inside Family A: episodes that start facing a deposit (C-fuel-front style), then near one, then the full layout | the rewarded behaviour is a two-step reflex once the agent faces matter; PPO fails at "get to matter and try it" in unseen layouts. Once in the competent basin (BC init), RL at entropy 0.01 reaches 0.84 held-out intake caused (4.7d), so a curriculum that reaches the basin without demonstrations is the Track A route | PPO learns grasp-front-REACT across layouts within about 1e6 at stage 1 (C-fuel-front: random success 0.44 per episode), and the skill transfers to the next stage | 3 seeds x 1e6 per stage on fresh pools, held-out evaluation |

**Objective side**

| id | proposal | why | predicts | test |
|---|---|---|---|---|
| O1 | Report D3 for reward-only learners on thermal / ignition-primary / mixing / catalysis as "not reward-driven under `intake`", and compare learners there only through arms with an intrinsic experimentation drive (curiosity about own-caused observation change, ICM / RND, CAM's experimentation) | H1: the signal cannot reward these events; for ignition it rewards a competing event | no reward-only learner (any budget) passes these four; an intrinsic-motivation arm that beats chance on them would be the first discriminating result | WS-EXP's ppo_icm arm (running) is the first test; prediction: ignition / thermal caused rates above random only if the bonus rewards self-caused cell changes, not novelty in general |
| O2 | An evaluator-blind, observation-level "own-effect" signal as a declared Track A objective: reward the agent for observation changes in its front cell that follow its own action (matter or heat changes beyond the action's direct effect) | makes cell firings, mixing products and catalytic conversion rewarding without naming them or reading hidden state | thermal / ignition / mixing / catalysis caused rates rise above random for PPO; intake unaffected | 1e6-3e6 PPO on mixL with intake + own-effect; D3 per type |
| O3 | Do not price energy fully (D6-69: collapse to WAIT), but report energy efficiency | the pilot's PPO still EMITs (18%) and REACTs empty-handed (96% of REACTs); nothing in `intake` discourages waste, and every arm dies at 130-145 ticks | a small fixed price (lambda 0.1-0.25 in `priced_intake`) removes EMIT and empty REACTs and lengthens life without collapsing to WAIT, giving more experiments per life | 2 x 1e6 PPO on mixL at lambda 0.1 / 0.25; EMIT share, episode length, intake caused |

**Learner side**

| id | proposal | why | predicts | test |
|---|---|---|---|---|
| L1 | Species-equivariant policy and per-species recurrent memory (`experiments/diagnosis/phase2/eqnet.py`, a declared architectural prior: species ids are interchangeable labels) | the competent intake rule is species-equivariant (grasp what is in front; remember which species paid), but the pilot's network must learn it separately for 6 ids, each rewarded only in the worlds where that id is fuel | intake caused on fresh worlds rises above random within 3e6 on `intL` / `mixL`, where the plain network learns nothing (4.5) | `eq-intL-s0`, `eq-intL-e01-s0`, `eq-mixL-s0` (4.7b). RESULT (1 seed each): NOT confirmed at 3e6. No gain on d3-fresh-intake in either intake-only run; one weak, unreplicated held-out gain in the mixed run (+0.05 intake caused). The bias is cheap and declared; test it next with a curriculum (E3) or longer budgets, not alone |
| L2 | Behaviour-cloned initialisation, then RL (BC -> PPO), as an upper-bound diagnostic (not Track A evidence) | the network can represent competence (4.4) | under H1, RL from the clone keeps or raises intake and ERODES the unrewarded thermal / ignition heating; if instead everything improves, H1 is weaker than claimed | `bcrl-mixL-s0`: PPO (pilot hyperparameters) from the clone, 2e6 on `mixL` (4.7c). RESULT (3 runs): as predicted under H1. Heating is unlearned within about 1e5 in 3 / 3 runs. At entropy 0.01, held-out intake competence rises to 0.84 caused (return 6.3-6.7, about 150x the pilot PPO); at 0.05 it erodes (2 / 2 seeds). RL can refine and generalise intake from the right starting basin |
| L3 | Entropy coefficient 0.01, or a decaying schedule | entropy stays at 0.95-0.99 of uniform | if entropy pinning blocks learning, ent_coef 0.01 learns intake on unseen worlds where 0.05 does not | `intL-e01-s0/s1`, `mixL-e01-s0` (4.7a). RESULT: NOT confirmed from scratch. Entropy falls and training reward rises about 1.5x, but unseen-world intake caused is unchanged in 2 / 2 seeds. Decisive from a competent start: 0.84 against 0.27 intake caused after 2e6 (4.7d) |
| L4 | In-context identification (meta-RL): many fresh worlds, recurrent policy, an explicit outcome-of-own-REACT input. A per-species memory (L1) is the minimal version | intake's last factor of 2 (reflex 0.45 vs experimenter 0.94) needs remembering which species paid | P(a second rewarded REACT in the episode, given a first) on held-out worlds rises above random's (0.0-0.4 with too few events today; 0.56-0.85 for PPO on its training worlds, where it is memorised) | the in-context probe of `diag.py delays` on held-out worlds |

## 7. Representative failure trajectories (for the Observatory's failure pages)

Evaluator-side discovery trajectory records (`discovery/trajectory.py` format: `header.json` + `trajectory.npz`,
0700; the standard rollout engine, so no learner internals). The Observatory's failure pages (OBSERVATORY 5.1) can
replay them. Each directory also holds `summary.json`, which lists per world the mechanism type, whether any agent
caused the primary manifestation, credited chemistry, episode lengths, REACT attempts and the first world trigger
tick.

Root `/workspace/crucible6-runs/diag/trajectories/`. All records are on the same world set as the pilot's held-out
set, one episode per world, so they can be shown side by side; the exception is the tiny8 familiar record.

| record (directory) | policy | world set | per type: worlds where an agent caused the primary (intake / thermal / ignition / mixing / catalysis, of 16) | trajectory.npz sha256 |
|---|---|---|---|---|
| `ppo-s0-10003279-exp_heldout` | **pilot PPO s0 @1e7 (the failure)** | pilot held-out (80) | 2 / 4 / 4 / 0 / 0 | `7c9c194ff6f0f799b1642387610f8e545c09b1ad32d9191756145fa56dc871dd` |
| `random-s0-0-exp_heldout` | pilot random s0 (control) | pilot held-out (80) | 0 / 2 / 0 / 0 / 0 | `0a119609731ed46eefe9b8b9be606b96d64f7f5fc302051e26e360eacf459046` |
| `tiny8-s0-1022502-tiny8` | tiny8 PPO @1e6 on its OWN 8 worlds (memorised success) | tiny8 (8) | intake 1/2, others 0 (mean net chemistry 55 per world) | `49ef96beb50d6d97baa323c2b1a2bbe571563204608eba7dca2231557dde61d7` |
| `tiny8-s0-1022502-exp_heldout` | the same checkpoint on held-out worlds (memorisation failure) | pilot held-out (80) | 0 / 3 / 3 / 0 / 0 | `a2fba59ae413e306c3b5da86a8b7a42d632c781cc5db73a8ec7d932bcdc7eb62` |
| `bc-mix-s0-0-exp_heldout` | BC clone, PPO network (reference: what the same network can do) | pilot held-out (80) | 7 / 12 / 12 / 1 / 1 | `6a924ef17564cd20854d38dbea0899e44f9c5ec7d723b0aa71ff4623ce4a243a` |

Representative failure worlds of the pilot PPO, one per type, from `ppo-s0-10003279-exp_heldout/summary.json`.
Both agents live their whole life (about 145 ticks), REACT 3-12 times each with an empty or non-fuel carry, and
nothing is ever credited:
* `heldout/11` (intake): REACT attempts 11 / 7, net chemistry 0 / 0, episode lengths 148 / 146;
* `heldout/0` (thermal): REACT attempts 9 / 12, no heating to threshold, no firing;
* `heldout/2` (ignition): REACT attempts 6 / 10, no firing;
* `heldout/10` (mixing): REACT attempts 3 / 11, no firing;
* `heldout/1` (catalysis): REACT attempts 10 / 12, no firing.

The BC clone's record on the same worlds shows the contrast: heating to firing in 12 of 16 thermal and 12 of 16
ignition worlds.

## 8. Verified versus assumed; resources

**Verified (by code run on this branch, development data):**
* The instrumented evaluator reproduces WS-EXP's held-out numbers exactly for the same checkpoints (section 2).
  `tests/test_diag_phase2.py` (2 tests, passed on 29 / 85) checks action-for-action equality with
  `rollout.run_episode`, and that the training observer leaves training bit-identical.
* WS-EXP's pool contents and evaluator records were checked against WS-EXP's manifest (sha256) before use. Pilot
  checkpoints were checked against WS-EXP's state files (sha256). Nothing was written under
  /workspace/crucible6-runs/exp.
* Every new training pool is disjoint (requested and used seeds) from every pilot evaluation set
  (`assert_disjoint`).
* All numbers in sections 3-4 come from the files named there. Every comparison with a CI uses the hierarchical
  bootstrap of `analyze.py`.

**Assumed, approximate or limited:**
* Diagnostic runs are ONE seed each, except the pilot's 3. Their readings rest on large, qualitative contrasts (30x
  vs 1x; 0.03 vs 0.48), not on small differences. Second seeds are listed in section 4.7 where they ran.
* The memoryless reflex, the type-blind experimenter and the BC clone are FEASIBILITY REFERENCES. The clone was not
  run through the D3 verifier; its caused rates are compared with the verifier's controls on the same worlds only.
* The teacher's caused rates use one acting slot (the other WAITs); clone, reflex, PPO and controls use both agents.
* "Energy spent per tick" is computed from the declared cost table, the action and last_ok (heat moved = 8 on a
  successful APPLY_HEAT). It ignores the rare case of an unaffordable action.
* The heat-type attribution caveat (H11) is a reading of the WAIT-only control and of the delays measurement. The
  proposed attribution (E1) has not been implemented or calibrated.
* L1-C / D6-69 / WS-WM figures are quoted from their documents, not re-run.

**Resources.**
* CPUs 28-29 / 84-85 only, two 2-thread processes at a time, no GPU.
* CPU: about 16 logical-CPU-hours in all (training runs 10.2 process CPU-h; the rest evaluations, pools,
  teacher collection, cloning, references and tests), against the 30-40 CPU-h guidance.
* Wall: 02:20-06:50Z. The agent was terminated by an API 403 at about 05:2xZ and resumed at 05:40Z; no run
  died (all were detached).
* Disk: 316 MB under /workspace/crucible6-runs/diag (cap 2 GB). The largest items are checkpoints (3.2-3.9 MB each,
  about 6 per run), the pools (about 50 MB) and the teacher data (13 MB).
* Throughput on one physical core (2 logical CPUs): PPO about 1,900-2,050 active transitions / s; the
  species-equivariant network about 900-1,000 / s.

**Tests.** `tests/test_diag_phase2.py`: 2 passed (taskset 29,85; 127 s and, on the final code, 151 s). Only this module was run: no `src/`
file was changed by this workstream. The new code lives under `experiments/diagnosis/phase2/` and imports src
read-only.
