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

Code `9025cf0f0`..`62ca0dc4a` (the rules' mathematics is identical in the agent).

Protocol:
- 10 seeds. Each seed is one lifetime: 60 learning objectives, then 30 held-out objectives with learning off.
- R = 24 decisions per objective, return gamma^t at verified achievement.
- Every rule sees the same objectives for a given seed.
- Paired differences are over the seeds' mean returns, with a bootstrap 95 % interval and a sign-flip p.

Evidence: `docs/evidence/MULTISCALE2/lab/`.

**2.1 Procrastination condition (`--bias 1.0`), honest author ratings.**

| rule | achieved (learn / held-out) | return (learn / held-out) | information share | necessary info | useless info | steps on ineffective | premature abandonment | route switches |
|---|---|---|---|---|---|---|---|---|
| L (no strategic level) | 0.743 / 0.640 | 0.445 / 0.386 | 0.39 | 0.36 | 5.83 | 4.44 | 0.71 | 4.22 |
| G1 (generation 1) | 0.835 / 0.790 | 0.554 / 0.491 | 0.32 | 0.10 | 3.94 | 2.68 | 0.11 | 0.48 |
| **G2u (generation 2, unlearned)** | **0.935 / 0.927** | **0.630 / 0.594** | 0.27 | 0.27 | **2.64** | **2.13** | 0.25 | 1.95 |
| G2u, soft tilt instead of the focus | 0.898 / 0.860 | 0.555 / 0.534 | 0.30 | 0.25 | 3.56 | 3.32 | 0.58 | 4.75 |
| G2u, geometric (decreasing-hazard) delay prior | 0.943 / 0.907 | 0.598 / 0.581 | 0.29 | 0.36 | 2.96 | 2.44 | 0.50 | 3.71 |
| G2u, no execution / strategy split | 0.948 / 0.920 | 0.602 / 0.576 | 0.29 | 0.33 | 2.94 | 2.44 | 0.42 | 2.20 |
| G2u, gen-1 uniform delay 1..8 | 0.945 / 0.913 | 0.640 / 0.589 | 0.27 | 0.23 | 2.54 | 2.34 | 0.15 | 1.93 |
| G2u, no information gate | 0.923 / 0.877 | 0.604 / 0.560 | 0.31 | 0.28 | 3.31 | 2.17 | 0.27 | 1.93 |
| G2u, no suspend | 0.892 / 0.853 | 0.595 / 0.535 | 0.24 | 0.20 | 2.38 | 3.01 | 0.15 | 1.11 |
| G2u, full VPI (scale 1) | 0.917 / 0.897 | 0.602 / 0.583 | 0.28 | 0.36 | 2.81 | 3.27 | 0.35 | 2.94 |
| G2f (learned models, full authority) | 0.923 / 0.913 | 0.652 / 0.603 | 0.28 | 0.28 | 2.47 | 2.40 | 0.17 | 1.97 |

Column definitions:
- "Necessary info": information actions that changed what the next step does, per objective.
- "Useless info": information actions that changed nothing.
- "Premature abandonment": effective strategies left with progress and never completed.

Paired against G1 (10 seeds):
- G2u: +0.075 [+0.042, +0.111] learning and +0.103 [+0.068, +0.141] held-out (p 0.002, 10 of 10 seeds higher).
- L - G1: -0.109 learning and -0.105 held-out.

Against G2u, every ablation is lower on held-out return:
- soft tilt -0.060
- geometric prior -0.013
- no execution split -0.018
- no gate -0.034
- no suspend -0.059
- full VPI -0.011
- uniform delay -0.005 (n.s.)

Selected and set as the agent's defaults: the focus over the listed tools (not a soft tilt), the information gate,
suspend, the execution split, `vpi_scale = 0.25`, and the uniform-mixture delay prior. The gen-1 uniform prior is
as good *here*, because the lab's delays are all at most 8. The mixture is kept for long-delay outcomes such as
live replies.

What generation 2 does better, and how:
- It spends fewer decisions on information that changes nothing (2.6 against 3.9 for G1 and 5.8 for L).
- It still takes the necessary information (0.27 against 0.10 for G1: the 0.95 focus starved it).
- It spends fewer steps on ineffective strategies (2.1 against 2.7), through terminate on confirmed failure and
  learned delays.
- It suspends a completed procedure while its outcome is pending, instead of repeating it.

What it does worse than G1:
- More premature abandonment (0.25 against 0.11) and more switches (1.95 against 0.48). Part of this is legitimate:
  suspend and terminate both count as switches. The rest is the cost of not over-committing.
- The geometric delay prior doubles premature abandonment (0.50). Its decreasing hazard means "the longer without
  evidence, the longer the remaining wait", which penalises persistence. The per-strategy delay models remove most
  of what is left.

**2.2 Learning and authority: where one-step accuracy and long-horizon usefulness differ.**

- **Honest ratings (2.1).** Learned models add little (G2f - G2u +0.022 learning, +0.009 held-out). The bootstrap
  is already near what this world allows.
- **Myopic learner.** It learns each strategy's one-step verified-success rate and uses it as the strategy's value.
  That makes it an *accurate one-step predictor*: generation 1's forecast test gives it authority 1.00 in every
  lifetime. With no evidence model behind its choices it prefers strategies with frequent procedural success
  (busywork, quick fixes), and it takes 0.14 necessary information against 0.27. Its returns are still similar to
  G2u's (0.624 / 0.634) because the evidence model's suspend / terminate still guards it.
- **The policy test (G2m-pt)** grants that same learner authority 0.03, which is correct: its policy is not better
  than the bootstrap's (-0.002 / -0.008).

**Misleading author ratings** (`--ratings misleading`): the proposer systematically misjudges which approaches
work, the case where learning must correct the bootstrap.

| rule | achieved (learn / held-out) | return (learn / held-out) | steps on ineffective | authority after 60 |
|---|---|---|---|---|
| L | 0.743 / 0.640 | 0.445 / 0.386 | 4.44 | - |
| G1 | 0.243 / 0.283 | 0.181 / 0.193 | 12.18 | - |
| G2u (unlearned) | 0.820 / 0.790 | 0.524 / 0.486 | 5.65 | - |
| G2l, per-point policy test | 0.817 / 0.817 | 0.535 / 0.516 | 5.23 | 0.08 |
| **G2l, remainder policy test** | 0.862 / 0.827 | 0.580 / 0.526 | 4.18 | **0.24** |
| G2f (learned, full authority) | **0.933 / 0.873** | **0.647 / 0.549** | **2.70** | (forced) |

- **Learning adds value beyond the bootstrap here.** G2f - G2u is +0.123 [+0.106, +0.140] learning and +0.063
  [+0.043, +0.083] held-out, 10 of 10 seeds. The learning curve is G2f's early third 0.621 against its late third
  0.660.
- **Generation 1 collapses** under misleading priors (0.18). With no learned prior and an evidence model that keeps
  "working" strategies on any intermediate success, it persists on whatever the proposer overrates.
- **The first policy-test design was wrong.** It randomised single disagreement points and then returned control to
  the bootstrap, so it estimated the value of a one-step deviation, not of the learned policy. The bootstrap
  reverses most one-step deviations, so authority stayed at 0.08 after 60 objectives for a policy worth +0.12.
- **The fix.** At the first disagreement of an objective (before it the two policies act identically), a coin
  decides which policy controls the rest of the objective. The doubly robust score of that one point is unbiased
  for the policy difference. That design earns authority 0.24 within 60 objectives and realises part of the gain
  (+0.056). AUTH150

**Diagnosis (directive 6, from these ablations, not guesses).** Generation 1's strategic learning showed nothing for
three separate reasons:

1. *Authority was tested on the wrong quantity*: one-step forecasts, which a useless (myopic) model passes.
2. *Its policy test, had it been one, would have needed whole-policy randomisation.*
3. *The comparative experience is too short.* Even the correct test needs tens of objectives for effects of
   0.05-0.12 per objective: about 40-80 at 2-3 randomised points, and tens of objectives with whole-remainder
   randomisation. CAM's 8-12-objective validations can never show learned strategic authority.

Where the bootstrap is already good (honest ratings), learning has little to add. Where it is bad, learning adds a
lot, and the remainder test lets it earn influence.

## 3. ServiceLab-Strategic under the procrastination condition, debug-scale agent on CPU (section 9 protocol)

RESULTS_CPU_SLS

## 4. ServiceLab-Causal: cross-family strategies (debug-scale agent on CPU)

RESULTS_CPU_SLC

## 5. Focused validation on the actual architecture (live Ornith-1.5-9B, m73.6 weights, GPU 3)

RESULTS_GPU

## 6. Verdict and integration recommendation

VERDICT
