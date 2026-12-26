# Implementation

Code: `swm/src/swm2/discovery/`. Runner: `swm/experiments/swm3/discovery/run.py`. Tests: `swm/tests/swm2/discovery/`. Raw records: `runs/` next to this file. Checkpoints and episodes: `artifacts/` (not in git; every file can be made again from its seed).

## Who may change what

| Part | Files | Changed by |
|---|---|---|
| Worlds, laboratory, judge, scoring, accounting, splits | `core`, `engine_*`, `worlds`, `evaluate`, `episodes`, `records`, `detect`, `audit`, `confirm` | nobody after the freeze; never by a learner or an improver |
| Learner weights | checkpoints of `neural` | training |
| Learner program (network size, update kind, losses, practice) | typed values `LEARNER` in `rsi` | the improver, through 24 fixed edit operators (the learned form, its combination with revision, and the way evidence is read were added on 2026-12-26 before the first recorded lineage) |
| Improver program (which edit when, how steps are spent) | typed values in `rsi` | the improver itself, through 10 fixed operators |
| Edit operators, architectures, losses | source code | Claude (engineering, a separate lineage) |

Nothing that a learner or improver produces is executed as code.

## Worlds

| Engine | File | What | Numerics |
|---|---|---|---|
| A | `engine_bodies` | bodies in the plane: distance laws, contact, sideways forces, trails, changing laws, retarded forces, encounters, terrain | kick-drift-kick |
| B | `engine_fields` | levels on a graph: nonlinear flow, valves, release chains, hidden stores, changing links, budgets, fuses | Heun, conservative fluxes |
| E | `engine_coupled` | bodies that leave and feel a trace | grid diffusion plus engine A's step |
| D | `engine_reactions` | reaction networks, written separately, confirmation only | LSODA |
| Crucible adapter | `engine_crucible` | hidden mechanisms of an earlier project, train and val splits only | as there |
| C | `engine_train` | real, small training runs: checkpoints, interventions on optimiser, data and model | real SGD and Adam |

A learner sees a `Lab`: legal experiments with prices, noisy measurements, counts, time step, noise level. The `Judge` asks for long rollouts under interventions the learner never made.

## The neural learner (`neural.py`)

1. **Activations (slow, shared by all worlds).** A small network looks at one sender -> receiver relation at a time (another entity, the entity itself, the control, the wall) and returns B numbers, some of which are a hidden state that runs along the experiment. `logs="wide"` adds sizes on a logarithmic scale with a spread of starting exponents. `touch` lets the hidden state multiply the present activations.
2. **Belief (fast, one per world).** A table of coefficients per receiver, sender type and activation. The rate of change of an entity is the sum over its relations.
3. **Update.** How a run changes the belief. Kinds: `solve` closed form with learned prior and strengths; `tied` the same with shared strengths; `refine` closed form plus learned iterative correction; `recall` learned weighing of remembered runs; `full` both; `sie` learned message passing; `fast` learned fast weights without closed form; `rwm` recurrent world model; `gd` learned gradient steps.
4. **Loss.** Log share of unexplained variance on future noise-free questions after every number of runs, plus the same relative to the local size of the rates, plus the error of whole predicted futures.
5. **Growth inside a world** (`grow.py`). A few new activations beside the old ones, trained on the world's own left-out runs, adopted only if they predict a run better that was not used for growing them. The start of the new activations is learned across worlds.
6. **Choice of experiments** (`neural_agent.py`, `chooser.py`). Random, fixed, disagreement per price, or a network trained on the branches of a privileged planner in training worlds.

7. **Learned form of laws** (kinds `law`, `whole`). The effects of one world are not independent numbers: a few hidden numbers of the world, of every entity and of every link appear in many effects at once. A decoder learned across worlds turns them into all effects. Inside a world only these numbers are inferred, and what the form cannot express is left to the closed-form belief. `whole` adds revision of old evidence.
8. **Library** (`library.py`). New members for unfamiliar kinds of worlds: a copy of the shared start practises 200 steps on 8 to 128 worlds of the kind and is chosen in later worlds by left-out error. `stream` finds the kinds itself in unlabelled worlds.
9. **Doubt** (`doubt.py`). Four degrees of trust in the own experience, chosen by left-out runs.
10. **Unmeasured entities** (`unseen.py`). The learner posits a body, fits its place, and keeps it only if left-out runs become more predictable.

## Experiments on what limits it

`courses.py` (error along whole courses), `variety.py` (number of laws at a fixed number of worlds), `quick.py` (a start trained for quick adaptation), `mllab.py` (real small network trainings).

## Self-improvement (`rsi.py`)

One round: measure symptoms on fresh worlds, draw children by a table (edit x symptom) that the improver has learned from its own earlier results, spend a fixed number of training steps on them, keep the best, and accept it only if it beats the *unedited parent trained with all the steps of the round* on worlds that were not used for choosing. Then the improver proposes a change of itself and keeps it only if the changed improver makes a better child from the same archived parent, on the same fresh worlds, with the same steps.

## Commands

Smoke test (all tests of this track, about three minutes on one core):

```bash
PYTHONPATH=src $P -m pytest -q tests/swm2/discovery
```

List every experiment and whether it is done:

```bash
PYTHONPATH=src $P experiments/swm3/discovery/run.py list "*"
```

Run or resume a group:

```bash
PYTHONPATH=src $P experiments/swm3/discovery/run.py go "N.train.G.*" 3
```

Rebuild the status from raw records:

```bash
PYTHONPATH=src $P -m swm2.discovery.audit
```

Tables, curves and `CONFIRMED.md`; the figure; the step-by-step traces:

```bash
PYTHONPATH=src $P -m swm2.discovery.tables
```

```bash
PYTHONPATH=src $P -m swm2.discovery.figure
```

```bash
PYTHONPATH=src $P -m swm2.discovery.trace
```
