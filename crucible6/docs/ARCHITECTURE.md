# Crucible 6.0 architecture

Status: M0 draft by the technical lead (2026-12-06). Decisions are recorded in DECISION_LOG.md; the binding
interface details for the current milestone are in INTERFACE_CONTRACTS.md.

## Design stance

One world state, one transition function, many emergent phenomena. Every layer of MASTER_SPEC Part 3 is a set of
**local rules over the same integer state**, never a separate subsystem with its own API. Higher-level phenomena
(tools, machines, computation, records, exchange, institutions) must be *arrangements* of lower-level state that the
same rules act on. A developer adds a new primitive rule only when no arrangement of existing rules can express a
needed phenomenon, and that is a DECISION_LOG event, not routine work.

Why integers: exact conservation (energy, atoms) is checkable every tick; the reference and batched backends can be
compared bit for bit; replay and forking are exact; no tolerance bookkeeping.

Why a small chemistry first: the C5 audit found finite authored menus (28 scalar primitives, 9 law templates, six
demand formats). Here the generator does not choose from reaction *kinds*: it draws atom compositions, and the set
of possible reactions is whatever conserves atoms. Bigger budgets give structurally richer chemistries with no new
code. Agents meet the laws only through consequences.

## Layers and how they extend the M1 substrate

| Layer (Part 3) | M1 (now) | Next extension (milestone) |
|---|---|---|
| 1 Kernel | integer state dict, pure step, counter RNG, canonical hashing, run store with action-log replay, checkpoints, forks, trace levels | sparse chunk activation; multi-resolution (coarse macro cells); learner checkpoints in the same store (M1 partial) |
| 2 Space/physics | 2-D bounded lattice, terrain, heat field with composition-dependent conductance, mobile matter diffusion, solidity from mass, collision | momentum-lite movement of objects; durability/wear; permeability as composition property (M2) |
| 3 Matter/energy | atoms -> species -> atom-conserving reactions with activation and catalysis; sunlight source, radiative sink, renewable and nonrenewable matter | bonds between adjacent cells' matter (attachment), composite materials whose properties derive from composition and arrangement (M2) |
| 4 Agents | embodied agents with energy metabolism, carry store, egocentric perception, elementary actions | heterogeneous bodies; agent-to-agent TRANSFER; larger populations (M3) |
| 5 Artifacts/computation | agents persistently reshape cells (walls, insulation, stockpiles) | **artifact = connected structure of bonded cells with persistent identity assigned at construction**; ACTIVATE applies energy/signal at an artifact's interface cell and the *same physics* propagates through it; excitable/threshold species give switching and memory (grounded computation); a bounded VM as an optional, metered artifact class (abstract computation) (M2) |
| 6 Communication/knowledge | EMIT of meaningless symbols, observed by neighbours | inscriptions = matter patterns or record cells readable by RECORD_READ; channel range/bandwidth/cost configs; shared records (M3) |
| 7 Science/maths | laws hidden in params; consequences observable | evaluator-side probe interface (sealed interventions, unseen states, OOD mechanisms); agents' records as hypotheses tested by the evaluator; separate formal proof kernel with resource bounds (M4) |
| 8 Economy/society | resources from explicit processes; no money, employers or income | TRANSFER and commitment records as generic primitives; exchange/organisation only as agent constructions (M5) |
| 9 Generation/curricula | generator with chemistry budgets; admission without scripted solutions | open-ended curricula (UED/POET-style) over generator budgets; agent-generated challenges recorded as world forks (M4-M6) |

## Execution backends

* **Reference** (`ref/`): numpy, explicit per-agent and per-reaction loops in the order the contract states. Slow
  and obviously correct; used by tests, replay verification and admission.
* **Batched** (`jaxb/`): JAX, the same semantics vectorised over cells and vmapped over worlds; agents processed in
  the per-tick order with `lax.scan` (agent counts are small in micro worlds); `lax.scan` over ticks for rollouts.
  Bit-identical to the reference (INTERFACE_CONTRACTS 3.3). Performance budgets are recorded only after profiling.
* Scales: micro (1-16 agents, 16x16..64x64, thousands of parallel worlds), meso (16-256 agents, persistent),
  macro (>= 1,000 agents, chunk-sparse, event-driven) — in that order, each only after the previous is validated.

## Learner tracks

Track A (random init, elementary interface only) is the primary track. Tracks B (engineered tools), C (pretrained
with real weight updates and frozen controls) and D (scripted/oracle diagnostics, never evidence of learning) are
kept separate in the experiment registry; every experiment declares its track and the priors it was given.

## Integrity

Learners receive only `env.observe` output. Hidden params never leave the simulator side. Evaluator probes, sealed
seeds and acceptance tests live outside any learner-readable path. M1 runs Track A baselines in-process (our own
code); untrusted learners will run out of process under a separate uid (INTERFACE_CONTRACTS 8) before any
long-duration autonomous experiment (E11).

## Reuse of Crucible 5

Pending the reuse assessment (docs/research/C5_REUSE_ASSESSMENT.md, M0): expected reuse is ideas and selected code
from the event-sourced kernel (snapshot/replay/fork design), the seccomp/Landlock sandbox (isolation), the science
module (open hypothesis language + replication tests, for M4) and the statistics/anti-forgery machinery
(`research/stats.py`, acceptance checker ideas). The digital civilization stays available as an optional seeded
advanced-world mode on the recovered branch; it is not a dependency of Crucible 6.
