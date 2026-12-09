# E2 diagnosis: the observation-only reference on Family A v2 thermal (WS-DX, 2026-12-09)

**DEVELOPMENT DIAGNOSTICS.** No fix is declared here. Written and committed before any change to the reference or the
verifier.

## Question
On A2-thermal, the observation-only reference was REJECTED by D3 generalization in E1 (protocol 8.9). Is the cause:
* the reference controller: an observation-only policy that does not cope with A v2's thresholds, which are drawn in
  the measured window; or
* the worlds: in some fraction of A v2 worlds the thermal cause cannot be reached, triggered or observed?

## What failed, exactly
This is `e1-a2-v2_thermal_r0` under DISC_D3 v2: val and test-novel blocks 2000-2031, 32 worlds each.
* Reproducibility passed. The caused rate was 0.359 against chance 0, with CI95 [0.23, 0.48], and the candidate was
  ahead in 0.53-0.56 of worlds.
* The test-novel part of generalization failed on the per-world rule ALONE:
  * caused rate 0.312, CI95 [0.19, 0.44];
  * the candidate was ahead in 0.47 of worlds, below the 0.50 the rule requires.
* The nuisance part passed (ahead in 0.59 of worlds).
* The privileged plan reached 0.86-0.88 in both sets and was ahead in 1.00 of worlds.

## Method
`src/crucible6/discovery/disc_diag_a2.py`, run on the same blocks: A2-thermal and A2-ignition, val and test-novel,
2000-2031, which gives 64 worlds and 128 agent-episodes per type. Evidence: `evidence/raw/DX-e2-20261209/diagnosis_*.json.gz`.

For each (world, slot):
* **The reference as the verifier runs it.** `ControllerArm` obs_only: type-informed "heat" protocol, the record's
  `protocol_params` (heat_max 40), one life, DISC_D3 v2 attribution.
* **An instrumented copy of the same experimenter.** Its heat_watch is re-implemented line for line and logs each
  heat experiment: the species, whether it is X, the heats applied, the front heat reached, and the exit reason
  (changed, plateau, budget or heat_max). It reproduces the reference's outcome in 128 / 128 agent-episodes per type.
* **"reachable".** Does THIS slot make the law manifest by walking to its cheapest-to-face X deposit cell and
  applying heat every tick until the law fires or its energy runs out? The law is active and attribution is DISC_D3
  v2. This is the best an observation-only agent can do if it heats the right cell first.
  * A first version measured the post-tick heat peak with the law inert, as `idle.heat_peaks` does, and compared it
    with T. It underestimated reachability, because the reaction tests the heat before diffusion and radiation. It
    was replaced; only the law-active measure is used below.
* **The privileged plan** (heat up to 40), and the experimenter with relaxed resources (energy at the cap, 4 x the
  horizon).

## Results

| type / split | agent-episodes caused (reference) | reachable (direct heating) | privileged success | relaxed experimenter | worlds with any caused | worlds with a reachable slot | worlds with no caused but a reachable slot |
|---|---|---|---|---|---|---|---|
| A2-thermal val | 23 / 64 | 55 / 64 | 55 / 64 | 42 / 64 | 18 / 32 | 32 / 32 | 14 |
| A2-thermal test-novel | 20 / 64 | 56 / 64 | 56 / 64 | 45 / 64 | 15 / 32 | 32 / 32 | 17 |
| A2-ignition val | 26 / 64 | 54 / 64 | 54 / 64 | 52 / 64 | 23 / 32 | 32 / 32 | 9 |
| A2-ignition test-novel | 24 / 64 | 63 / 64 | 63 / 64 | 54 / 64 | 19 / 32 | 32 / 32 | 13 |

Failure classes of the reference's non-caused agent-episodes:

| type / split | W: slot cannot trigger even by heating directly | C1: never heated an X cell | C2: stopped by its plateau rule below T | C3: stopped by its energy reserve below T |
|---|---|---|---|---|
| A2-thermal val | 9 | 18 | 9 | 5 |
| A2-thermal test-novel | 7 | 12 | 10 | 15 |
| A2-ignition val | 9 | 22 | 3 | 4 |
| A2-ignition test-novel | 1 | 24 | 5 | 10 |

Further observations:
* **C1.** The experimenter heated 1-2 other species first, each until its plateau rule or its budget stopped it. It
  ended at 15-20 energy (its reserve is 24) without reaching X.
* **C2.** It gave up 9-23 heat units below T.
* **C3.** It ran out of energy 7-50 below T.
* **Direct heating cost.** Reaching T by heating the right cell directly takes 9-29 APPLY_HEATs (median 17-18), about
  170 of the 300 initial energy.
* **Worlds.** Every world has a reachable slot: 32 / 32 in each set and type. W is a per-slot property: in about
  14% of thermal (world, slot) pairs, the slot's nearest X deposit is too costly to heat with one life. It never
  holds for both slots of a world. Privileged success equals reachability.

## Diagnosis
**The worlds are not at fault.**
* In every A v2 thermal and ignition world, at least one agent slot triggers the law within one life by heating its
  nearest X deposit directly.
* The privileged plan succeeds wherever that is true.

**The reference controller is at fault.** On A v2, its single life holds about one heating attempt (about 170 of 300
energy). It spends that attempt badly in three ways:
1. It heats species in a FIXED first-seen order, so in a given world it either picks X first in both slots or wastes
   its life on a distractor (C1: 30 of 128 thermal agent-episodes).
2. Its plateau rule (stop when the heat rose by less than 2 over 2 heats) fires near T on A v2's slow approach to
   threshold (C2: 19).
3. It keeps a 24-energy reserve (C3: 20).

Because the reference is deterministic and the verifier runs a controller once per (world, slot), a world counts as
positive only if one of two fixed attempts lands. A learner is evaluated with E = 4 episodes of 2 agents. The
reference's world-positive fraction (0.47-0.56) therefore understates what the verifier would see from a stochastic
policy with the same per-episode success.

**Ignition** has the same pattern: C1 dominates, and it passed generalization narrowly in E1.

## What this implies (no change made here)
* A revised reference has to be declared in a commit and then validated on FRESH blocks only (not 2000-2031). Its
  changes would be:
  * a per-episode random species order from a declared hash stream;
  * E = 4 episodes per world, as for learners;
  * a heat-protocol stop rule fitted to one-attempt worlds: a longer plateau window and the reserve lowered to one
    heat's cost.
* Family A v2 generation stays untouched.
* The W slots, and the one-attempt-per-life budget, are properties of A v2's measured window. They lower every
  observation-only policy's per-episode rate but leave every world reachable. They are reported, not changed.
