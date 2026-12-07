# L1-V proposal: viability learning control (workstream EL, 2026-12-07; branch c6/el6 from feat 08e3ba8af)

**Status: PROPOSAL. Nothing is registered and nothing was run for evidence.** The development pilots in section 9 are
development data on the level-0 PILOT validation pool (never sealed, never evidence), about 4 CPU-h, pinned.

**Bottom line.**
* The claim, metric, criteria, controls and sealing below can be frozen now.
* The signal and learner variant cannot. All three obvious designs failed in development pilots: survival stayed
  below WAIT-only's 300 ticks every time.
  * The `viability` signal continued from the L1-C intake learner, with L1's entropy coefficient 0.05: the policy
    stays near-random. 164 -> 185 ticks at 5.7M agent-steps.
  * The same with entropy 0.01: the policy collapses to WAIT. 299 ticks, net chemical energy 0, at 2M agent-steps.
  * The `survival` signal: the agents abandon acquisition. 208 ticks, net chemical energy 0.3, WAIT 56%.
* I therefore propose a short, bounded **Phase A** of development pilots (about 10 CPU-h, needs your approval) for
  one signal variant that targets the observed mechanism: a cost-pricing schedule.
* Registration follows only if a Phase A variant clears a frozen go/no-go gate on the pilot validation pool.
* If none does, L1-V stays OPEN, with a documented negative development result.

## 1. Claim

**One sentence.** A Track A recurrent PPO learner from random initialisation, trained only on declared
environment-provided signals that are functions of its own observed energy, sustains itself on sealed level-0 worlds.
Its agents outlive the WAIT-only policy by a preregistered margin. WAIT-only's 300 ticks (E0 / basal) is the
frugality bound: no policy can exceed it without acquiring more energy than it spends.

**What it would establish: viability competence at level 0.**
* Net energy acquisition beyond every cost paid. By the exact bound in section 5, ep_len > 300 holds iff the agent's
  net chemical energy exceeds all of its action costs (plus cap spill).
* So the agent must be both frugal and acquiring.
* This is the half of "elementary control" that L1-C did not establish. L1-C's intake learner dies at 168 ticks,
  against WAIT-only's 300.

**What it would not establish:**
* observation-only learning in the MASTER_SPEC sense. The signals are environment-provided (D6-7) and declared,
  although they are computable from the agent's own observation (section 2);
* anything beyond level-0 curriculum worlds (no learning at default level 3 in any pilot);
* multi-species chemistry, communication or cooperation;
* viability learned from the frugality-priced signal alone, from scratch. If the registered design uses an intake
  stage first (section 4), the claim is "intake then priced", and it says so.

## 2. The signal

**What "prices frugality" means in the world's terms.**
* An agent's energy changes each tick by:

  dE_t = (credited chemical energy of its own successful REACT) - (action cost) - basal - (cap spill)

  * action cost: MOVE 2; TURN, GRASP, REACT, APPLY_HEAT, RELEASE, EMIT 1 each; WAIT 0;
  * basal: 1 per tick alive;
  * E0 = 300.
* A signal prices frugality as well as intake when one energy unit spent on an action costs the agent exactly as much
  signal as one energy unit gained from its own reaction is worth.
* The candidate signals:

  | signal | per-tick value (/16) | WAIT scores | relation to survival |
  |---|---|---|---|
  | `viability` (existing mode) | dE_t | -1/16 per tick | prices both, plus the upkeep |
  | net balance (B) | dE_t + basal = intake - action cost - spill | 0 | its undiscounted sum is (net chem - costs) / 16; for an agent that dies, (ep_len - 300) / 16, the survival estimand itself |
  | `intake` (L1-C) | credited reaction energy | 0 | prices intake only (costs are free) |
  | `survival` (existing mode) | 1 per tick alive | 300 ticks' worth | prices lifetime only, with very delayed credit |

**Observation-available.**
* The agent's own observation vector holds `energy` (= E / 1000, exactly invertible) and `denergy`
  (= clip(dE / 32, -1, 1)), plus its last action (one-hot) and `last_ok`.
* So dE_t, the action cost of the last action, and hence `viability`, B and `intake` (= dE + basal + react_cost on a
  successful REACT, D6-22) are all computable by the agent from its own consecutive observations.
* None of them is a hidden evaluator score (MASTER_SPEC: "Do not use hidden evaluator scores as rewards").
* The evaluator's metric, ep_len with exact react attribution, is never fed back.
* Training uses no intrinsic reward (plain PPO).

**Why it does not hand over the answer.**
* The signal is outcome feedback about the agent's own energy. It says nothing about which species is fuel, where it
  is, which reaction direction is exothermic, or when to stop.
* WAIT, MOVE, GRASP and REACT are never rewarded as such. Positive signal arrives only after the multi-step chain
  completes (find fuel, grasp the right units, REACT an exothermic reaction), and every step of the chain is charged.
* This is the same information a body's metabolism gives. It is weaker than `intake`, which hides costs.
* Like L1-C, B is "reward equal to the metric's undiscounted form". The scope note will say so.

**The difficulty this creates (measured).**
* Ladder D6-22: `viability` from scratch collapses to WAIT at about 2M steps at every level, including level 0. Its
  dense component is a cost gradient pointing to inaction.
* Section 9: continued from a learner that already acquires (L1-C), the same gradient either does nothing (high
  entropy) or wins and causes collapse (low entropy).

**Proposed Phase A signal (needs a lead decision like D6-22, because it adds a signal mode): priced intake with a
schedule.**
* r_t = [intake_t - lambda_t x (action cost_t + spill_t)] / 16.
* lambda_t rises linearly from 0 to 1 over the first half of stage 2, then stays at 1. At lambda = 1 this is exactly
  B (WAIT = 0).
* The schedule is part of the declared signal: environment-side, fixed before training, not adaptive.
* The rationale comes from P3 (section 9): at 1.3M steps a mostly-WAIT policy that still acquired in some worlds
  existed transiently (20% of validation worlds above 300) before collapsing. A gradual price lets the learner trim
  waste while acquisition still pays.

## 3. Worlds, level and pools

* **Level 0** (`env.ladder.level_cfg(0)`: deposit_fraction 0.35, deposit_max 24; a single-species option abundant
  near every agent). Everything else is the default WorldConfig: 32x32, 4 agents, E0 300, basal 1, horizon 512,
  22 actions.
* **Training pool:** the L1-C level-0 pool, 1,024 worlds from `ladder.train_seeds(0, .)` (3,000,000+, top bit clear).
  I rebuilt it at 08e3ba8af. Its content hash `pool_bytes` sha256 d2e87943cea9add9... is identical to L1-C's pool,
  so the generator changes since L1-C do not affect v1 level-0 worlds. It will be recorded by content hash at
  registration.
* **Development validation pool:** `ladder.validation_seeds(0, .)`, 64 level-0 worlds (top bit set; pilots only;
  never sealed).
* **Sealed evaluation:** 128 level-0 worlds from a FRESH salt minted by the evaluator procedure after training ends,
  exactly as L1-C:
  * sha256(experiment id, salt, i) | 2^31, with level-0 selection on salt-derived candidates;
  * stored only under /root/.crucible6_sealed/l1v/;
  * disjoint by construction from training (top bit);
  * checked disjoint from the pilot validation pool and from L1-C's and L1-A2's sealed sets.
* Evaluation: 2 policy-sampling episodes per world, plus WAIT-only (deterministic, 1 episode). Unit: each agent's
  first episode.

## 4. Learner and baselines

* **Learner:** the L1 PPORNN (266,951 parameters) with l1_common.PPO hyperparameters, 5 learner seeds.
  * **Stage 1, intake** (Track A, random initialisation). Recommended: REUSE the five registered and reviewed L1-C
    learners (seeds 0-4; same pool content; their sealed set is not reused). This saves about 60 CPU-h.
  * Alternative: retrain stage 1 with fresh learner seeds 10-14. That costs more but removes any dependence on L1-C.
  * **Stage 2, the frugality-priced signal:**
    * parameters from stage 1, a fresh Adam (the stage-1 schedule ended at lr 0), lr 3e-4 annealed over stage 2;
    * entropy coefficient and stage-2 budget fixed from Phase A;
    * everything else as L1.
* **Controls and baselines (all on the same sealed worlds):**
  * random (uniform);
  * frozen (the network at random initialisation, per seed);
  * **WAIT-only**, the frugality bound (300 exactly);
  * **stage-1-only** (the intake learner without stage 2). This attributes any survival gain to the priced stage.
    It is reported, and gating only if you want the signal's role tested.
* **Reported, not gating:**
  * an **intake-continued** control: stage 1 continued under `intake` for the same stage-2 budget. It separates
    "more training" from "priced signal";
  * the **Track D privileged ceiling** (`chemist` on hidden params): 2,109 net chemical energy at level 0, survival
    365-492 ticks across levels (EL_ladder). This shows the task is achievable, but it is privileged.

## 5. Metrics, survival bound, estimand and pass criteria

**Survival bound (exact, per agent-episode).**
* Energy accounting: E_end = E0 + net_chem - C_act - basal x ep_len - spill.
* Here net_chem is the signed credited energy of the agent's own successful REACTs (L1-A2 attribution, verified every
  tick), C_act >= 0 the action costs, spill >= 0 and E_end >= 0.
* Hence **ep_len <= E0 + net_chem** (basal 1). For any policy with net_chem <= C_act, ep_len <= 300.
* WAIT-only meets 300 with equality: no costs and no intake. It is the frugality bound.
* "Reaching the survival bound" alone (ep_len close to E0 + net_chem, i.e. no waste) is met trivially by WAIT-only.
  So the bound is a validity check and a diagnostic, never the claim. The claim needs ep_len > 300.
* Validity: every agent-episode satisfies ep_len <= E0 + net_chem, and the energy identity closes exactly. Otherwise
  INVALID, as L1-C.

**Estimand.**
* Delta = E_seeds E_worlds [ep_len(trained) - ep_len(WAIT-only)], per (seed, world) averaged over agents and 2
  episodes.
* CI: hierarchical bootstrap over learner seeds x sealed worlds (`evalx.l1a2.hierarchical_replicates`, 10,000
  resamples, a new stream name), two-sided 95%.
* A world-level CI (worlds resampled, seed means fixed) is reported as in L3.

**Pass criteria (proposed; frozen at registration).** L1-V PASSES iff all of:
1. Delta(ep_len, WAIT-only): CI95 lower bound > 25 ticks, and Holm-adjusted one-sided p < 0.05. 25 ticks = 25 energy
   units of surplus over every cost (8.3% of E0, the L1 margin scale).
2. At least 4 of 5 learner seeds individually beyond WAIT: seed mean ep_len over the sealed worlds > 300.
3. ep_len(trained) - ep_len(c) has CI95 lower bound > 25 for c in {random, frozen}.
4. Validity: every agent-episode is recorded, attribution and energy identity have no mismatch, and the sealed set
   verifies.
* Holm runs over tests 1 and 3.
* Reported, not gating:
  * net chemical energy vs each control;
  * E_end;
  * the fraction of agent-episodes beyond 300 and at the horizon (concentration: L1-C's median was 0);
  * the stage-1-only and intake-continued comparisons;
  * action histograms;
  * per-seed deltas.

**Positive controls and trivial-policy checks.**
* **Achievable at all:** the Track D privileged ceiling, survival far above 300 (privileged; shows the worlds permit
  it).
* **Achievable from observation:** an observation-only scripted forager, built in Phase A. It uses only the agent's
  own observation (window, carry, energy, denergy, last action and ok) plus memory, and finds fuel by trying a
  species and reading denergy. It must exceed 300 on the pilot validation pool. This is the L3 lesson (section 8):
  check that the needed information is obtainable by an observation-only body before training on it.
* **Not met by a trivial policy:**
  * WAIT-only gives Delta = 0 exactly, so it fails by construction.
  * Grasp-and-hold or react-cycling reflexes cannot exceed 300 by the bound (cycling nets <= 0, D6-22).
  * Random and frozen survive about 129 ticks.
  * These are checked on the pilot validation pool before registration.

## 6. Seeds, budget and power

**Seeds.**

| use | learner seeds | worlds |
|---|---|---|
| evidence stage 1 | L1-C's 0-4, reused, or fresh 10-14 | training pool above |
| development (pilots, this doc and Phase A) | L1-C seed 0, 2 for stage-2 pilots; 19,000+ for any fresh development training | the pilot validation pool only |

**Power.**
* L1-C's survival CI against WAIT-only had a half-width of about 7.5 ticks: -132, CI [-139, -124], with 128 sealed
  worlds x 5 seeds.
* With a margin of 25, MDE80 is about 25 + 2.8 x SE, which is about 36 ticks. A design whose pilot shows Delta >= 50
  on the validation pool is therefore adequately powered.
* The Phase A gate below asks for that.

**CPU (measured: 9.2k agent-steps/s on 8 CPUs, 4 devices x 2 threads; about 0.24 CPU-h per million agent-steps).**

| item | CPU-h |
|---|---|
| this proposal's pilots (done) | about 4 (upper bound 4.2, wall x CPUs) |
| Phase A (proposed): 2 seeds x priced-intake schedule at 10M stage-2 steps, plus 1 entropy variant x 1 seed, plus the observation-only forager | about 10-12 |
| full run, stage 1 reused: 5 seeds x 20M stage 2 | about 24 |
| full run: intake-continued control, 5 x 20M (reported) | about 24 |
| full run: evaluation and sealing | about 3 |
| **full run total, stage 1 reused** | **about 51** (27 without the intake-continued control) |
| fresh stage 1 instead (5 x 50M) | adds about 60 |

## 7. Known failure modes, and what a FAIL means

* **Collapse to inaction.** Under any frugality price, the immediate gradient is a cost; acquisition pays only after
  a chain. If the learner cannot make acquisition profitable faster than it learns to stop acting, it converges to
  WAIT (P3), and Delta tends to 0 from below. This is the most likely FAIL.
* **No discrimination.** The policy stays high-entropy and wasteful (P1). Survival rises a little; acquisition stays
  unselective, with endothermic reactions and reversals (0.47 of L1-C's REACTs undo the previous one).
* **Frugal but not acquiring.** The survival signal leaves agents just below 300 (P2), so they fail the margin.
* **Concentration.** A few agents or worlds exceed 300 while most do not. The mean can still fail; criteria 2 and the
  reported fractions expose it.
* **Overfitting** to the training pool: guarded by the sealed set.
* **Stage-1 dependence:** if stage 1 is reused, the result inherits L1-C's learners. The scope note says so.
* **What a FAIL would mean:** this learner, at this budget and with this declared signal schedule, does not acquire
  viability at level 0. It would NOT mean viability is unlearnable: the positive controls exist, and in P3 20% of
  validation worlds were transiently above 300. L1-V would remain OPEN, and L1 stays PASSED-SCOPED.
* **INVALID:** any validity check fails; nothing is concluded.

## 8. Lessons from L3 that apply

* **Can an observation-only body obtain what it needs?**
  * L3's BC diagnostic read INFORMATION: the fuel identity on L1i-r was not readily obtainable from observation.
  * Level 0 is different. The fuel species can be found by experiment within an episode: grasp a unit, REACT, read
    `denergy`. Every element of that is in the agent's own observation.
  * Evidence that it is obtainable: under the L1-C intake policy (observation-only inputs), 6.1% of pilot-validation
    agent-episodes exceed 300 and 2.9% reach the horizon. P3 had 20% of worlds above 300 at 1.3M steps.
  * The registration gate still asks for the observation-only scripted forager as an explicit positive control.
    If the forager cannot beat 300, the level is the problem, as in L3.
* **Positive control in the same pipeline.** Use the same evaluator path for the forager and the learner, and verify
  the evaluator before sealing (as the BC diagnostic did).
* **Freeze readings before data, and amend only pre-result.** Phase A's gate is fixed in this doc (below). Its
  outcome sets only the entropy coefficient and the stage-2 budget, within stated ranges.
* **Trivial baselines and majority-style traps.** WAIT is the trivial policy here, and the bound makes it fail by
  construction. Concentration is reported, not averaged away.

**Phase A go/no-go gate (frozen now).**
* At least one priced-intake variant, on 2 development seeds, at the end of its development budget, reaches
  validation-pool mean ep_len >= 350 (Delta >= 50, about twice the margin) in both seeds.
* It must keep net chemical energy >= 50, so that a WAIT collapse cannot pass.
* The observation-only forager must exceed 300.
* Otherwise, no registration, and L1-V stays OPEN with this documented negative development result.

## 9. Development pilots run for this proposal (DEVELOPMENT DATA ONLY)

**Setup.**
* `scripts/l1v_pilot.py`: stage 1 = L1-C learner seed 0 (`run-A/seed0/learner.msgpack`).
* Stage 2: fresh Adam; the level-0 training pool (content = L1-C's); 64 envs x 4 agents; 4 devices x 2 threads, 8
  CPUs each.
* Evaluation on the 64-world level-0 pilot validation pool, first episodes, 2 episodes. WAIT-only = 300.
* Raw outputs: `/workspace/crucible6-runs/l1v-pilots/` (per-run SHA256SUMS). Copies of the small files:
  `evidence/raw/L1V-dev-pilots-20261207/`.

| pilot | stage-2 signal | ent | agent-steps | ep_len (median) | > 300 | horizon | net chem | WAIT share |
|---|---|---|---|---|---|---|---|---|
| stage 1 (L1-C s0) | - | - | 0 | 163.9 (138) | 6.1% | 2.9% | 78.9 | 3.5% |
| P1 | viability | 0.05 | 5.73M | 184.8 (158) | 7.0% | 3.5% | 68.5 | 10.3% |
| P2 | survival | 0.05 | 3.28M | 207.8 (208) | 0.0% | 0.0% | 0.3 | 55.7% |
| P3 | viability | 0.01 | 0.66M | 188.4 (164) | 8.4% | 3.5% | 60.1 | 17.4% |
| P3 | viability | 0.01 | 1.31M | 287.8 (279) | 8.6% | 2.5% | 21.4 | 89.9% |
| P3 | viability | 0.01 | 3.28M | 299.1 (299) | 0.0% | 0.0% | 0.0 | 99.7% |

* World-level Delta vs WAIT, CI95:
  * stage 1: -136 [-146, -126];
  * P1 at the end: -115 [-126, -103];
  * P2 at the end: -92 [-93, -91];
  * P3 at 1.31M: -12 [-18, -6], with 20% of worlds above 300;
  * P3 at the end: -0.9 [-1.0, -0.9].
* **Reading.**
  * Pricing frugality on top of an intake learner moves it toward inaction, not toward efficient acquisition.
  * With L1's entropy coefficient 0.05 the policy stays near-uniform. Its entropy bonus (about 0.05 x 2.9 per step)
    dwarfs the per-tick cost differences (1-2 / 16), so frugality is barely learned.
  * With 0.01 the cost gradient wins within about 2M steps and the policy collapses to WAIT.
  * The survival signal drifts the same way more slowly, abandoning acquisition first.
* Phase A's schedule is aimed at exactly this. Its success is not assumed.

## 10. Alternatives considered

| alternative | outcome |
|---|---|
| `viability` from scratch | fails (L1-A, L1-A2, ladder) |
| `viability` / `survival` continuation | fails in pilots (section 9) |
| intake + exploration bonus (RND / count) | RND delays the collapse but does not prevent it (ladder) |
| a larger discount (gamma 0.999) under `survival` | strengthens the lifetime gradient, but credit for an early REACT stays far from the extra lifetime; a candidate for Phase A only if the schedule fails |
| privileged shaping (e.g. reward for grasping the fuel species) | rejected: hands over the answer and uses hidden params |
| redefining the claim as "reaches its own survival bound E0 + net chem" | rejected: WAIT-only meets it trivially |

**Decisions needed from the lead:**
1. approve Phase A (about 10-12 CPU-h);
2. accept a new declared signal mode for the priced-intake schedule (env.signals, like D6-22), or name an alternative;
3. reuse the L1-C stage-1 learners, or retrain stage 1 fresh;
4. whether the stage-1-only comparison gates.

## 11. Phase A (D6-68): result. Gate: **FAIL** (development data only)

**Outcome.**
* **Forager (positive control): PASS.** The observation-only forager lives 457 ticks on average, well above 300.
* **Learner: FAIL.** Every priced-intake configuration ends at or below WAIT-only's 300 ticks, in both development
  seeds.
* Under the frozen gate, L1-V is **not registered** and stays **OPEN**, with a documented negative development
  result.
* No frozen procedure section is drafted.

**The `priced_intake` signal mode** (`env.signals.priced_intake`, VecEnv `signal_schedule={"ramp_steps": R}`):
* Definition:

      r_t = [dE_t + basal_paid_t + (1 - lambda_t) * spent_t] / 16

  * basal_paid = min(basal, E_{t-1}).
  * spent = cost_paid + heat_moved:
    * cost_paid = c(a_{t-1}) if E_{t-1} - basal_paid >= c(a_{t-1}), else 0. This is the v1 charging rule; c is the
      declared cost table.
    * heat_moved = min(heat_units, E_{t-1} - basal_paid - heat_cost) when a_{t-1} is APPLY_HEAT and last_ok = 1,
      else 0.
  * lambda = min(1, env steps since reset / R), fixed when the environment is constructed. Phase A used
    R = (stage-2 updates x 64) / 2, i.e. lambda goes from 0 to 1 over the first half of stage 2.
* **One refinement of your example formula, which you should confirm.** APPLY_HEAT moves up to heat_units (8)
  energy into the front cell in addition to its cost of 1. With c(a) alone, lambda = 0 would NOT equal intake on
  APPLY_HEAT ticks (the endpoint test caught it). "spent" therefore includes the moved heat. It is computable from
  the agent's own observation: last action, `last_ok` and E_{t-1}.
* Cap spill stays inside dE at every lambda.
* Tests (`tests/test_signals_priced_intake.py`, 5 passed):
  1. On the ref and jax backends, the signal recomputed from the agent's own observation stream (energy x 1000,
     last-action one-hot, last_ok, the declared costs; lambda from the declared schedule) equals the environment's
     signal on every step of 220 random-ish steps, over 3 worlds x 4 agents with successful REACTs and deaths. It is
     exact at lambda in {0, 1}, and within 1e-6 at fractional lambda (float32).
  2. Endpoints on reference-step transitions: lambda = 0 equals `intake` exactly; lambda = 1 equals
     B = (dE + basal_paid) / 16 exactly; WAIT scores 0 under B.
  3. Only observation-visible keys are read: agent_alive and agent_energy (previous state); agent_last_denergy,
     agent_last_action and agent_last_ok (next state). All are a subset of observe.STATE_KEYS_READ. A call with only
     these keys gives the same result, and the function body names no params, pool or cell fields.
  4. The schedule must be declared, is refused for other modes, and the signal refuses to run without lambda.
* `priced_intake` is v1-only; v3 VecEnv refuses it.

**The forager** (`scripts/l1v_forager.py`; `tests/test_l1v_forager.py`, 3 passed):
* It is constructed from the declared configuration only, and its module imports only jax, `crucible6.schema` and
  `crucible6.config`.
* `policy_step(params, hidden, obs, first, key)` reads only obs["grid"] and obs["vec"] and its own hidden memory. It
  is traced under jit and is deterministic.
* It runs through the learner's own `make_evaluator` path.
* Results on the 64-world level-0 pilot validation pool, first episodes, deterministic:

  | forager version | ep_len | median | > 300 | horizon | net chem | worlds > 300 | WAIT share |
  |---|---|---|---|---|---|---|---|
  | v1 | 275.7 | 174 | 36.7% | 26.2% | 489 | 35.9% | |
  | **v2** | **457.1** | **512** | **84.0%** | **77.0%** | **1,568** | **93.8%** | 20.9% |

  * v1 had a steering bug: a diagonal target made it turn left and right forever.
  * v2 moves ahead while the target is ahead, then turns. v2 is the version kept.
  * v2's result was re-run and reproduced exactly (`forager_final_eval.json`).
* **The information is obtainable from observation, and a frugal, acquiring policy exists at level 0.**

**Every learner configuration tried (stage 2 from the L1-C learner of the named seed).**
* Settings: fresh Adam, lr 3e-4 annealed, priced_intake, lambda 0 -> 1 over the first half; 10.65M agent-steps;
  evaluation every 2.13M on the pilot validation pool, 2 episodes.
* Ranges set by Phase A: entropy coefficient in [0.01, 0.05]; stage-2 budget 10.65M (my stated full-run budget was
  20M).

| config | seed | final ep_len (median) | > 300 | net chem | WAIT share | world Delta vs WAIT, CI95 | trajectory |
|---|---|---|---|---|---|---|---|
| ent 0.02 | 0 | 300.2 (300) | 0.2% | 0.7 | 99.9% | +0.25 [-0.17, +1.00] | 204 ticks / chem 104 at 4.3M (lambda 0.80), then collapse to WAIT by 6.4M |
| ent 0.02 | 2 | 300.0 (300) | 0% | 0.0 | 100% | -0.04 [-0.07, -0.02] | 251 / chem 45 / WAIT 66% at 6.4M, collapsed by 8.5M |
| ent 0.01 | 0 | 299.9 (300) | 0.2% | 0.0 | 100% | -0.10 [-0.27, +0.01] | 207 / chem 121 at 4.3M, collapsed by 6.4M |
| ent 0.05 | 0 | 183.8 (159) | 7.0% | 65.0 | 12.0% | -116 [-126, -106] | near-random throughout (180-190) |
| ent 0.05 | 2 | 185.1 (160) | 6.1% | 55.9 | 12.4% | -115 [-124, -105] | near-random throughout (171-186) |

* Stage-1 references (L1-C, same pool):
  * seed 0: 163.9 ticks, net chem 78.9;
  * seed 2: 158.1 ticks, net chem 50.8.
* Gate (frozen): both seeds must reach ep_len >= 350 with net chem >= 50 in one configuration. Best: ent 0.02,
  301 / 300 ticks with net chem 0.7 / 0. **Not met.**
* **Reading.**
  * The cost-pricing schedule delays the collapse but does not prevent it. While lambda < 1, acquisition still pays
    and survival rises (to 204-251).
  * As the price approaches the full cost, PPO drops acquisition entirely and converges to WAIT. This is the
    survival-by-inaction bound, exactly 300.
  * With entropy 0.05 it never collapses, but it never becomes frugal or selective either.
  * The forager shows that the information and a policy reaching about 457 ticks exist from the same observation.
    So, unlike L3, the bottleneck is the learner's optimisation under a cost-priced signal, not information or
    observability.
* A FAIL here means only that this learner and this signal family, at these budgets, do not reach viability. It
  does not mean viability is unlearnable.

**CPU (wall x CPUs, upper bounds).**
* Phase A runs: 3.14 + 3.32 + 2.01 + 2.29 + 1.93 = 12.7 CPU-h. This double counts a 5-minute overlap of two runs on
  24-31, worth about 0.7.
* Forager evaluations: about 0.6.
* Tests: about 0.1.
* **Total about 13 CPU-h** (cap 15). The proposal's own pilots used about 4 more.

**Raw outputs.**
* `/workspace/crucible6-runs/l1v-phaseA/` (per-run SHA256SUMS; forager files) and `/workspace/crucible6-runs/l1v-pilots/`.
* Archive: GitHub pre-release `c6-l1v-dev-evidence-20261207`, asset `c6-l1v-dev-raw-20261207.tar.zst` (25,387,455
  bytes, 72 entries, sha256 0a3a367741fda9315f7017871632e6183a9a5225a7cafec46158dd94588b9d40).
* Small copies: `evidence/raw/L1V-phaseA-20261207/`.
* Checksum note: in every pilot and Phase A run, the final `pilot.log` line `done` was written AFTER that run's
  SHA256SUMS. `head -n -1 pilot.log` matches the recorded sha256 in all 8 runs, and the script now writes the final
  log line first.
