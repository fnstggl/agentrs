# L2 design note: prediction and intervention on discoverable hidden mechanisms (workstream EL, 2026-12-07)

**Status: DESIGN NOTE.**
* Nothing is registered, proposed for a run, or run for evidence.
* Two smoke tests were run (about 0.3 CPU-h, CPUs 28-31). They are development data only.

L2 (MASTER_SPEC): "A learner improves prediction and intervention performance on discoverable hidden mechanisms."
This note follows contract v4 section 7.2 and says what exists, what must be built, and what it costs.

## 1. Which hidden mechanism, and why it is discoverable from the agent's own interaction

**Mechanism.** An M4 family target reaction (contract v4 section 4.1): a reaction plus its hidden v2.1 condition
program. The program decides when the reaction fires from local quantities.
* **Start with `M4-thermal`** (`gen.families4`): conditions read heat on the reaction's cell and its neighbour sums.
* Follow with `M4-regulatory`: conditions read a regulator species that the reaction does not consume.

The program, its constants and the evaluator's mechanism record are hidden: `schema.HIDDEN_PARAMS` /
`env.public.WITHHELD`, plus the E11 leak audit.

**Why it is discoverable from the agent's own interaction:**
* **Affordances.** The agent can manipulate exactly what the gate reads:
  * APPLY_HEAT moves heat_units of its own energy into the front cell;
  * GRASP / RELEASE load reactants;
  * WAIT lets heat diffuse.
* **Sensing.** It can observe the consequences: product matter appearing in the window (coarse, log-compressed
  channels), its own energy change after REACT, and exact local reads by MEASURE(q) (heat, matter units).
* **Identifiability is admission, not assumed.** N13 / contract 4.3 (`gen.identify`) admits a world only if a Track D
  experimenter that uses ONLY learner affordances (elementary actions, MEASURE, its own observations; no params) can
  tell the true program from k = 4 skeleton-matched alternatives, within T_id ticks and E_id energy.
  * Development pass rates after D6-42: thermal 28/48, regulatory 22/48, mixed 24/48.
* **Making it matter (contract 7.2).** The family variant for L2 must make the only exothermic opportunity near the
  agents gated by the target mechanism. Then intake requires acting on the gate, for example heating the reactant
  cell into the condition's range before REACT. This variant does not exist yet (section 7).

## 2. What the learner predicts

* **Interface: `PL.predict(ls_snapshot, obs_history, rec_state, actions_plan, h)`**, contract v4 section 7.2, already
  implemented in `learn.pop`.
  * Given the learner's own observation history and a planned sequence of its OWN actions, it returns a distribution
    over the learner's own coarse observation bins (`nets.obs_bins`, 4 bins) for every window cell and grid channel,
    h ticks later.
  * Inputs and outputs are in the learner's observation space. Nothing hidden enters or leaves.
* **Registered prediction targets (proposal):**
  * cells: the front cell and its two side cells;
  * channels: the target reaction's product matter channel(s), plus heat;
  * horizons h in {1, 2, 4};
  * plans from a small declared library: {heat x n, then REACT or WAIT}, n in 0..3.
* **How the learner learns to predict.** From its own experience only. The predictive head
  (`PredictiveFactorisedActorCriticGRU`) is trained by a self-supervised auxiliary loss: the log-likelihood of its own
  observed future bins at horizons 1 and 2, after the actions it actually took (already implemented, DP-aware).
  * No evaluator output, params or ground truth enters training.

## 3. How a sealed evaluator scores predictions without that score ever being a reward

* **Sealed worlds.** Minted after training by the evaluator (L1-C pattern; D6-13 / D6-29 salts). SAME and
  NOVEL-PARAM splits come from `gen.mechsplit`, with split salts held by the evaluator.
* **Queries (evaluator side, never learner-visible):**
  * The evaluator forks sealed-world states near the gate: within ±25% of the condition's critical value, computed
    evaluator-side from `rx_cond`.
  * It conditions the learner on the observation history that leads to the fork.
  * It asks `PL.predict` for each registered plan.
* **Ground truth.** The evaluator simulates each plan on a copy of the fork with `ref.step`, which uses the hidden
  params, then computes the realised bins with `observe` and `obs_bins`.
* **P** = mean log-likelihood of the realised bins over registered cells and channels, on DISCRIMINATING queries
  only (see below).
* **Never a reward:**
  * P is computed in a separate evaluator process, after training, on frozen learner snapshots. `predict` is pure:
    nothing is sampled, updated or stored.
  * Queries, forks, alternatives and scores are never written where a learner can read them (E11 jail and leak
    audit). The training loop has no path to them.
  * The learner's training signals are only:
    * (i) the declared environment signal, for the intervention arm;
    * (ii) its own self-supervised prediction loss, computed from its own observations.
  * So a P result is a claim of **learning to predict from observation**.
  * An I result under `intake` is a **resource-signal** claim, like L1-C, and is labelled as such.
* **Why discriminating queries (smoke test 2 finding).** On an admitted M4-thermal world, with random states and a
  heat-then-wait plan, the mean log-likelihood over the front row's cells and channels was:

  | predictor | mean log-likelihood |
  |---|---|
  | untrained head | -1.386 (= uniform) |
  | marginal | -0.090 |
  | **persistence ("nothing changes")** | **-0.023** |

  * Most cells and channels do not change in 2 ticks, so an unfiltered P is won by persistence.
  * Fix: score only queries where the simulated outcome under the TRUE program differs, at a registered
    cell/channel bin, from the outcome under at least one of the k = 4 identifiability alternatives
    (`gen.identify.alternatives`). There, persistence and marginal predictors cannot win without the mechanism.
  * Report the unfiltered P too.

## 4. What "intervention performance" means

* **I** (co-primary, contract 7.2): the agent-credited net chemical energy from **mechanism-gated** (target)
  reactions per agent-episode, on sealed SAME and NOVEL-PARAM worlds. That is `env.signals.intake_energy` restricted
  by events to the target reactions.
* Because the only exothermic opportunity near the agents is gated (section 1), a high I requires setting the gate's
  inputs (heat, regulator) before reacting.
* Reported with it:
  * gated-REACT success rate per attempt;
  * energy spent on interventions (heat moved);
  * the learning curve I(init) -> I(trained).

## 5. Baselines and controls

**For P:**
* **Prior-only / marginal:** per registered cell and channel, the bin frequencies over training-world observations
  (also query-conditional on the current bin).
* **Persistence:** predicts the current bins.
* **Random:** uniform over bins.
* **Frozen:** the predictive head at initialisation, which in the smoke test equals uniform.
* **Memory-only (two variants):**
  * (a) action-blind: the same network and loss with the action plan masked to WAIT. It can learn dynamics from
    history but not the effect of its own interventions.
  * (b) episodic k-NN: realised bins of the nearest stored training transitions, keyed by (observation features,
    plan).

  On NOVEL-PARAM, where constants and thresholds are redrawn, memorisation should fail while a learned mechanism
  should generalise.
* **Model-free** (contract 7.1): the same architecture without the head; a linear probe on frozen representations
  to the gated outcome.

**For I:** random, frozen and WAIT-only.

**For both:**
* **Shuffled-mechanism** (contract 7.1): trained on worlds whose target condition programs are redrawn per episode
  among skeleton-matched alternatives. No stable mechanism exists, so this separates mechanism knowledge from
  generic competence.
* **Track D ceiling:** the identifiability experimenter, for scale only.

## 6. What exists

| piece | status |
|---|---|
| MEASURE(q) | Implemented in `ref.step4` and `jaxb` (bit-equal, WS-M). Noise stays OFF until keyed by a run secret (D6-46 / C6-ISO-15, WS-ISO). L2 must not depend on noise or touch that code. |
| observe v4 | Implemented (EL): readings, records, record channel. |
| M4 families + N13 identifiability + MechSplit | Implemented: `gen.families4`, `gen.identify`, `gen.mechsplit`. Usable for L2 / L4 pilots (D6-42); D6-40 gates lifted by D6-46. |
| VecEnv on v4 worlds | Works on both backends (smoke test 1: two admitted M4-thermal worlds; ref and jax, 16 steps of random actions; obs grid 7x7x36, vec 183, 56 actions). |
| PL.predict (learner side) | Implemented and tested on a toy: head, auxiliary loss, pure `predict`. Smoke test 1 called it on v4 shapes: probs [B, A, 7, 7, 36, 4]. |
| PL.predict (open part) | The EVALUATOR side does not exist: query generation, discriminating filter, scoring harness, sealed procedure. No learner has trained a predictive head in a v4 world yet. |
| evalx.science (E9) | PASSED-SCOPED (constructed source); natural headlines n_min_natural = 64 and layout holdout for learner science (N19). This is the **Track B** claim route (c6claim/1). It is not the Track A P metric above, and could serve a later, separately labelled science arm. |

## 7. What must be built

1. **L2 family variant (with WS-CD, whose area this is).** `M4-thermal-L2` / `M4-regulatory-L2`: the only
   exothermic option near agents is the gated target. Identifiability on; a recorded family-level design.
2. **Pools.** Admission plus identifiability cost about 40 s per admitted world on one core (smoke test 1: 43 s and
   37 s):

   | pool | CPU-h |
   |---|---|
   | 1,024-world training pool | about 11 |
   | 128 sealed SAME | about 1.4 |
   | 128 sealed NOVEL-PARAM | about 1.4 |
   | shuffled-mechanism pool (redrawn programs per episode, which needs generator support) | about 11 |

3. **Evaluator query generator** (WS-N or EL, evaluator role):
   * forks near the gate;
   * the discriminating filter via `identify.alternatives` plus simulation;
   * the plan library and registered cells;
   * runs in the evaluator jail;
   * tests that no query artefact is learner-reachable (E11-style).
4. **Scorer.** P (and baselines) and I (event-restricted intake). The smoke test shows a query-and-score round trip
   takes about 2.3 s on 4 CPUs, unbatched; it needs batching.
5. **Baseline predictors:** marginal / persistence (trivial), action-blind (a learner flag), episodic k-NN (needs a
   transition store).
6. **Training runner** for `PopLearner(predictive=True)` on v4 worlds, with R2 resume (m3_pilot pattern).
   * **Open risk:** learning from scratch in M4 worlds may fail the way level 3 did in L1 (no intake learning in
     15M). A curriculum, or the L4 transfer result, may be needed. This must be piloted.
7. **Throughput measurement** of v4 training steps. Not done. v4 adds records, readings and v2 layers, and
   smoke-scale timings include compilation.

## 8. CPU estimate (to be firmed up by a measured v4 throughput)

| phase | items | CPU-h |
|---|---|---|
| development pilots | pools: thermal training 1,024 about 11 + validation 64 about 0.7; 2 seeds x predictive learner x 20M about 12-20 (v4 cost unknown); queries and scoring about 2 | **about 25-35** |
| full run | pools: training about 11, sealed SAME + NOVEL-PARAM about 3, shuffled-mechanism about 11; 5 seeds x {predictive, model-free, shuffled-mechanism} x 20-50M about 180; evaluation about 10 | **about 215** |

* Each further family adds about 25 for pools.

## 9. Smoke tests run for this note (development data only)

* `l2-smoke/smoke1.py`:
  * 2 admitted M4-thermal worlds (dev seeds, tag "l2-smoke/v1": 43 s and 37 s each);
  * VecEnv ref and jax, 16 random steps each (works);
  * PL.predict on v4 shapes (works).
  * 95 s wall on 4 CPUs.
* `l2-smoke/smoke2.py`:
  * the evaluator scoring loop on one admitted world, with an untrained learner;
  * log-likelihoods as in section 3;
  * a query round trip of 2.3 s.
* Total about 0.3 CPU-h (wall x 4 CPUs, both runs of smoke 1 counted).
* Outputs: `/workspace/crucible6-runs/l2-smoke/`; copies in `evidence/raw/L2-smoke-20261207/`.

## 10. Questions for the lead

1. Who builds the L2 family variant (CD) and the evaluator query generator (N or EL)?
2. Should P scoring on discriminating queries only be the primary, with unfiltered P reported? I recommend yes.
3. Should L2's first claim be P alone (observation-learning), with I reported under `intake` as a resource-signal
   claim? Or should both gate, as in contract 7.2?
4. Order: given the L1 level-3 failure, should the L2 pilot include a transfer arm (an L4-style source) from the
   start?
