# Multiscale strategic intelligence, generation 2: causal strategies, learned strategic decisions, censored progress, policy-level authority

Operator directive of 2026-12-03, "SECOND-GENERATION MULTISCALE CAUSAL, STRATEGIC AND PROCEDURAL INTELLIGENCE".
It continues `docs/MULTISCALE.md` from `feat/cam-multiscale` at 04f7e4d32 on branch `feat/cam-ms2`.

Generation 1 stays disabled (`ms.enabled=false`). Generation 2 runs only when `ms.enabled=true` and `ms.gen=2`.
Nothing here touches CAM Live, `/workspace/agentrs`, or GPUs 0-1.

- Code:
  - `predict/ms2.py`: the mathematics, pure functions.
  - `ms2_agent.py`: `MS2Controller`, a subclass of generation 1's controller.
  - `eval/servicelab_causal.py`: the ServiceLab-Causal environment.
  - `scripts/ms2_lab.py`: the strategy lab.
  - `tests/predict/test_ms2.py`: deterministic cases.

## 1. What generation 1 got wrong (the four deficiencies) and what replaces it

| | generation 1 (`predict/ms.py`) | generation 2 (`predict/ms2.py`, `ms2_agent.py`) |
|---|---|---|
| strategy | a text plus a tool family; 0.95 of every LCL distribution on that family | `Strategy2`: intended effect, causal hypothesis, expected intermediate outcomes, assumptions, and the tools its author expects to use (from any family). LCL's values are conditioned on the *intended consequences* (`strategy_goal2`). The focus covers the listed tools, whatever their family. Information actions are valued separately (row "information") |
| evidence | any verified positive intermediate outcome makes a strategy "working" (P = 1). A strategy without one after up to `delay_max = 8` matured decisions is presumed ineffective | Three levels are kept apart. *Procedural* verdicts (an action achieved its intended change) update *execution competence* only. *Strategic* evidence is verified objective progress, or an intermediate outcome whose predictive value has been *learned* (`MilestoneModel` Bayes factors, 1 until learned). *Ultimate* evidence is the verified objective. A verified negative objective-level observation is a *confirmed* failure |
| delays | uniform{1..8} from the strategy's start, counting every decision | `DelayModel`: discrete-time hazard of the productive steps an *effective* strategy needs before its first objective-level evidence. It is learned with censoring as a mixture cure model (pursuits that ended without evidence are weighted by P(effective given they survived)). There is a pooled model plus one per strategy, shrunk to the pool (`DelayFamily`). The clock runs only on productive steps: execution failures, information actions and pending verifications do not count |
| value | optimal stopping over one geometric-style delay | Semi-Markov: decisions to success follow a negative binomial (execution competence c) for each remaining productive step, mixed over the delay posterior. Optimal stopping with the best alternative as fallback |
| decisions | start / continue / adapt / investigate / switch | Adds `terminate` (confirmed failure) and `suspend` (the procedure is complete and its outcome is pending: do something else meanwhile; the outcome stays attributed). The value of information about alternatives (VPI) is scaled down (`vpi_scale = 0.25`; the lab shows full VPI interrupts procedures) |
| information | neutral actions were outside every family and so pushed out by the focus; a family's own read tools were inside it (live Ornith's read-first strategy raised the information share) | `InfoGate`: an information action keeps its prior mass while it measurably changes decisions. It is reopened at strategy start, after an execution failure or switch, and when the last information action changed the preferred state-changing operation. Each consecutive information action that changed nothing (or returned an observation already seen) multiplies the information mass by 0.35 (floor 0.02). Nothing forces outward actions |
| authority | an anytime-valid bet that the network's *one-step* forecasts beat the evidence model's | `PolicyTest`: at the first `k_rand = 2` points of an objective where the learned strategic policy and the unlearned bootstrap disagree, a fair coin (`q_min = 0.5`, recorded) decides. When the objective closes, the doubly robust score of each point (learned minus bootstrap eventual verified return, unbiased for any value model) is summed and bounded by `q_min / k_rand`, then feeds an anytime-valid restart betting test, one unit per objective. One-step forecast accuracy is still logged (`CalibrationLog`) but never grants authority |
| learning | Q_S (intra-option committed values) and a one-step "any verified positive" progress head | The same heads and shared network. The progress head is trained on *objective-level* progress labels. The learned policy mixes Q_S (`w_net = 0.5`) with the lifetime-learned statistical models (per-strategy delays, milestone Bayes factors). The bootstrap uses neither |

Representation details:
- The structured strategy text is encoded by the shared semantic goal encoder and the decision latent, which give the
  learned representation. The strategy's prompt line tells Ornith the approach, its expected intermediate outcomes,
  and (after a failed step) that a failed step calls for repair, not a new approach.
- Strategies come from Ornith (`GEN_USER2` asks for effect / why / expected outcomes / tools / probability).
- At debug scale (no backbone), the generation-1 tool-family candidates are the fallback. In ServiceLab-Causal, a
  labelled stand-in proposer (`slc_proposals`) gives four fixed approaches, one of them read-first. It is identical
  in every world and has no knowledge of which approach works.

Not done (procedural intelligence, directive 5): the skill infrastructure (`harness/skills.py`: induction, validation,
repair, `skill.run` as one PROCEDURE-level decision) was surveyed but not connected to strategies in this round.
Procedural persistence here comes from three things: the strategy's expected outcomes in the proposer's digest, the
repair hint after an execution failure, and suspend / adapt. Section 6 gives the evidence and the next step.

## 2. Strategy lab: mechanism selection (`scripts/ms2_lab.py`, no neural network, no backbone)

The lab is stylised and is not the agent. Strategy *types* recur across objectives:

- `quick`: one step, effective 35 %, verified "no effect".
- `build`: always effective, 4 steps, poor execution that a retried step repairs, verified intermediate outcomes,
  objective progress at step 3.
- `deploy`: 60 %, 5 consecutive steps, no signal before the last; half of the ineffective ones fail verifiably.
- `async`: 70 %, 2 steps, then the outcome arrives 5 decisions later even if CAM has left.
- `research`: 50 %, needs its information action first (genuinely necessary information).
- `busywork`: never effective, always verified procedural success (superficial).
- `fresh`: a newly available alternative.

There is also a "noise" information action (novel, irrelevant). Held-out objectives use unfamiliar variants of
every type (other lengths, delays and rates). The operational level is a shared base distribution with the
procrastination preference: about 45 % information actions without a strategic level.

Rules compared:
- `L`: no strategic level.
- `G1`: generation 1's `evidence_estimate` / `commitment`, with focus 0.95.
- `G2u`: generation 2 without learning.
- `G2l`: generation 2 with lifetime-learned delays, milestones and type priors, with policy-test authority.
- `G2f`: the same learned models at full authority.
- `G2m`: a *myopic* learner (one-step verified-outcome rates) whose authority comes from generation 1's forecast
  test.

Results: RESULTS_LAB

## 3. ServiceLab-Strategic under the procrastination condition, debug-scale agent on CPU (section 9 protocol)

RESULTS_CPU_SLS

## 4. ServiceLab-Causal: cross-family strategies (debug-scale agent on CPU)

RESULTS_CPU_SLC

## 5. Focused validation on the actual architecture (live Ornith-1.5-9B, m73.6 weights, GPU 3)

RESULTS_GPU

## 6. Verdict and integration recommendation

VERDICT
