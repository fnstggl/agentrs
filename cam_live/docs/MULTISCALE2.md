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

There is also a "noise" information action (novel, irrelevant). Held-out objectives use unfamiliar variants of every
type. The operational level is a shared base distribution with the procrastination preference: about 40 %
information actions without a strategic level.

Protocol:
- 10 seeds. Each seed is one lifetime of 60 learning objectives, then 30 held-out objectives with learning off.
- 24 decisions per objective; return gamma^t at verified achievement.
- Identical objectives per seed across rules.
- Paired differences are over seed means (bootstrap 95 % interval, sign-flip p).

Code `154f068f1` (the same mathematics as the agent). Evidence: `docs/evidence/MULTISCALE2/lab/`.

**2.1 Procrastination condition, honest author ratings** (`lab_procr.json`)

| rule | achieved (learn / held-out) | return (learn / held-out) | info share | necessary info | useless info | steps on ineffective | premature abandonment | route switches |
|---|---|---|---|---|---|---|---|---|
| L (no strategic level) | 0.743 / 0.640 | 0.445 / 0.386 | 0.39 | 0.36 | 5.83 | 4.44 | 0.71 | 4.22 |
| G1 (generation 1) | 0.835 / 0.790 | 0.554 / 0.491 | 0.32 | 0.10 | 3.94 | 2.68 | 0.11 | 0.48 |
| **G2u (generation 2, unlearned)** | **0.925 / 0.897** | **0.611 / 0.567** | 0.29 | 0.28 | 2.99 | 2.31 | 0.26 | 1.97 |
| G2l (+ lifetime learning, policy-test authority) | 0.917 / 0.907 | 0.628 / 0.589 | 0.28 | 0.30 | 2.70 | 2.60 | 0.17 | 2.00 |
| G2f (learned models at full authority) | 0.908 / 0.877 | 0.632 / 0.576 | 0.29 | 0.36 | 2.78 | 2.71 | 0.17 | 2.03 |

Paired comparisons:

| comparison | learning | held-out |
|---|---|---|
| G2u - G1 | +0.057 [+0.026, +0.091] (p 0.016) | +0.076 [+0.030, +0.125] (p 0.012) |
| L - G1 | -0.109 | -0.105 |
| G2l - G2u | +0.017 (p 0.010) | +0.021 (p 0.098) |

Ablations of G2u (return difference, learning / held-out):

| ablation | learning | held-out | verdict |
|---|---|---|---|
| soft relevance tilt instead of the focus | -0.080 (p 0.002) | -0.073 (p 0.002) | rejected |
| no suspend | -0.040 (p 0.004) | -0.052 (p 0.004) | rejected |
| full VPI | -0.023 (p 0.06) | -0.016 | kept at 0.25 |
| geometric delay prior | -0.014 (p 0.02) | +0.011 (n.s.); premature abandonment 0.46 against 0.26 | rejected |
| no information gate | -0.011 | -0.015 | n.s. |
| no execution/strategy split | -0.001 | -0.011 | n.s. |
| gen-1 uniform delay | 0.000 | -0.003 | n.s. |
| no VPI | -0.001 | +0.013 | n.s. |

Selected (the agent's defaults): focus over the strategy's listed tools of any family, suspend, the uniform-mixture
delay prior (equivalent here, safer for long delays), `vpi_scale = 0.25`, the gate and the execution split. The last
two are kept for the cases section 3 targets; *their lab effect is not significant*.

Against G1, generation 2:
- wastes fewer actions on information that changes nothing (3.0 against 3.9, and 5.8 for L);
- still takes about 3x the genuinely necessary information (0.28 against 0.10: the 0.95 family focus starved it);
- spends fewer steps on ineffective strategies (2.3 against 2.7);
- pays with more premature abandonment (0.26 against 0.11) and more switches (2.0 against 0.5). Part of that is
  legitimate, since suspend and terminate count as switches.

**2.2 Where one-step accuracy and long-horizon usefulness diverge** (`--world divergence`, `lab_divergence.json`):
superficial busywork (always verifiably "successful") is always offered, and the effective approaches give no
immediate verified signal.

| rule | achieved (learn / held-out) | return (learn / held-out) | steps on ineffective | authority after 60 |
|---|---|---|---|---|
| L | 0.657 / 0.720 | 0.437 / 0.506 | 6.12 | - |
| G1 | 0.620 / 0.570 | 0.426 / 0.418 | 6.08 | - |
| G2u | 0.820 / 0.853 | 0.590 / 0.641 | 4.48 | - |
| myopic learner, authority from gen 1's forecast test (G2m-fc) | 0.733 / 0.867 | 0.555 / 0.623 | 5.62 | **1.00** |
| myopic learner, authority from the policy test (G2m-pt) | 0.768 / 0.853 | 0.568 / 0.629 | 5.07 | **0.01** |
| myopic learner at full authority | 0.738 / 0.860 | 0.559 / 0.626 | 5.86 | (forced) |
| G2l (generation-2 learner, policy test) | 0.828 / 0.843 | 0.615 / 0.622 | 4.24 | 0.03 |

- The myopic learner learns each strategy's one-step verified-success rate and uses it as the strategy's value. It
  forecasts one step accurately, so the forecast test grants it full authority. That makes CAM worse:
  - G2m-fc - G2u is -0.034 [-0.056, -0.012] while learning (p 0.02);
  - G2m-full - G2u is -0.030 (p 0.03).
- The policy test grants it 0.01: **it distinguishes accurate prediction from useful decisions.** The test's own
  randomisation still costs a little (-0.022, p 0.08).
- In the mixed world of 2.1 the same myopic learner happens to be useful held-out (+0.033), so the divergence world is
  needed to show the difference.

**2.3 Learning where the bootstrap is wrong** (misleading author ratings: the proposer systematically misjudges which
approaches work; `lab_misrated.json`)

| rule | achieved (learn / held-out) | return (learn / held-out) | steps on ineffective | authority after 60 |
|---|---|---|---|---|
| L | 0.743 / 0.640 | 0.445 / 0.386 | 4.44 | - |
| G1 | 0.243 / 0.283 | 0.181 / 0.193 | 12.18 | - |
| G2u | 0.815 / 0.777 | 0.512 / 0.485 | 5.44 | - |
| G2l, per-point policy test (first design) | 0.820 / 0.800 | 0.532 / 0.515 | 4.84 | 0.04 |
| **G2l, remainder policy test** | **0.885 / 0.830** | **0.591 / 0.532** | 3.92 | **0.23** |
| G2f (learned, full authority) | 0.918 / 0.840 | 0.636 / 0.554 | 2.65 | (forced) |

- **Learning adds value beyond the bootstrap here** (it acquires which approaches actually work):
  - G2l - G2u: +0.079 [+0.050, +0.108] learning (10 of 10 seeds), +0.047 [+0.016, +0.087] held-out (p 0.021).
  - G2f - G2u: +0.124 learning and +0.069 held-out.
- **Generation 1 collapses** under misleading priors (0.18). Its evidence model keeps any strategy with an
  intermediate success, and it has no learned prior.
- **The first policy-test design was wrong.** It randomised single disagreement points and returned control to the
  bootstrap, so it estimated one-step deviations, which the bootstrap mostly reverses. It reached authority 0.04 for a
  policy worth +0.12.
- **The fix.** At the objective's first disagreement (before it the policies act identically), a coin decides which
  policy controls the rest of the objective. That design is unbiased for the policy difference, and it reaches 0.23
  within 60 objectives. LAB150

**Diagnosis (directive 6), from these ablations rather than guesses.** Generation 1's strategic learning showed no
value for three separate reasons:

1. *Its authority tested the wrong quantity.* One-step forecasts are passed by a useless myopic model (2.2).
2. *A policy test must randomise control of whole remainders.* Point-wise randomisation cannot see a better policy
   (2.3).
3. *The comparative experience was far too short.* Even the right test needs tens of objectives for effects of
   0.05-0.12 per objective. CAM's 8-12-objective validations cannot show learned strategic authority, whatever the
   mechanism.

Where the bootstrap is already good (2.1), learning adds little (+0.017 / +0.021). Where it is wrong (2.3), learning
adds a lot, and the remainder test lets it earn influence.

## 3. ServiceLab-Strategic under the procrastination condition, debug-scale agent on CPU (section 9 protocol)

Protocol: section 9 of MULTISCALE.md.
- Debug-scale agent on CPU, ServiceLab-Strategic, `lcl.base_read_bias = 20` with `--external-writes`.
- Worlds 0 and 1, seeds 1-2, 12 learning objectives each (24 paired objectives per world).
- MS2u at code `154f068f1`. L / MS0 / MS are section 9's runs (code `1babbde80`); the base agent is identical and
  `ms.gen = 2` is inert for them.
- Strategies here are generation 1's structural tool-family candidates (no generator at debug scale), so this tests
  the gen-2 *mechanisms* with the gen-1 *representation*.

Evidence: `docs/evidence/MULTISCALE2/cpu/sls_procr_w*.json`.

| world 0 / world 1 | L (current CAM) | MS0 (gen 1, unlearned) | MS (gen 1, learning) | **MS2u (gen 2, unlearned)** |
|---|---|---|---|---|
| achieved (of 24) | 4 / 5 | 21 / 12 | 18 / 12 | **23 / 14** |
| verified return | 0.167 / 0.206 | 0.632 / 0.377 | 0.492 / 0.372 | **0.651 / 0.427** |
| information-action share | 0.42 / 0.49 | 0.13 / 0.16 | 0.12 / 0.22 | **0.06 / 0.16** |
| decisions before the first state-changing action | 0.67 / 1.42 | 0.42 / 0.08 | 0.13 / 0.33 | 0.13 / 0.25 |
| route changes between state-changing actions | 1.46 / 1.88 | 0.71 / 1.79 | 1.00 / 1.33 | 1.00 / 2.08 |
| decisions on routes that cannot work | 0.33 / 1.08 | 1.21 / 5.17 | 1.75 / 5.75 | 0.92 / 6.29 |

Paired return differences:

| comparison | world 0 | world 1 |
|---|---|---|
| MS2u - L | +0.484 [+0.370, +0.591] (p < 0.001; achieved +0.79) | +0.220 [+0.054, +0.394] (p 0.021; achieved +0.38, p 0.004) |
| MS2u - MS0 | +0.018 [-0.087, +0.147] (p 0.79) | +0.050 [-0.062, +0.184] (p 0.46) |

**Reading.**
- On the environment built so that approaches coincide with tool families, generation 2's mechanisms do as well as
  generation 1's commitment: no significant difference.
- Both are far better than current CAM under the information-preferring proposer.
- Generation 2 halves the information share in world 0.
- It still spends many decisions on the platform route in world 1, where the platform never completes. Probably
  (not separately tested) this is because the heavy-tailed delay prior keeps a strategy with no verified signal
  plausible for longer than gen 1's uniform{1..8}.
- Whether generation 2's *representation* matters is the question of ServiceLab-Causal (section 4).


## 4. ServiceLab-Causal: cross-family strategies (debug-scale agent on CPU)

RESULTS_CPU_SLC

## 5. Focused validation on the actual architecture (live Ornith-1.5-9B, m73.6 weights, GPU 3)

RESULTS_GPU

## 5b. Procedural carry-forward: CAM's own plan executed without re-deliberation (`procedure.py`, `proc.enabled`)

**The live failure** (live session, runs 8-11, about 460 decisions, checked in the records):
- The browser harness completes a registration on a non-owned site by itself (test `test_au_browser_registration_external.py`).
- CAM never executed browser.fill / click, publish.*, discord.send_message or email.send.
- Its reasoning states the plan and the next step ("1. Register Reddit account NOW ... 2. Register HN ... Let me be
  decisive and start executing. First, gather state ..."). The next decision re-derives everything and ends the
  same way.
- Every primitive step costs 3.5-7 min of full 9B deliberation.
- The learned components do not change ordinary choices (TV(pi_ordinary, p_base) = 0).

The bottleneck is not strategy selection but carrying a decided procedure through primitive steps.

**Mechanism.**

*Capture.* After a fully deliberated decision, the plan CAM declared in its own reasoning becomes the active procedure:
- the chosen sample's thinking is read for a numbered list, or first / then / finally steps, with at least 2 steps;
- each step is kept in CAM's words;
- nothing is invented: no declared plan, no procedure.

*Execute.* While a procedure is active, each decision is a carried step:
- the proposer runs with thinking off (one short decode, 2 samples);
- a `procedure` digest block holds the plan, the steps done since it was declared with their results, and "execute
  the NEXT unfinished step with one tool call, using what the latest observations show; if every step is done or the
  page shows something unexpected, a failure or a human-verification request, say so instead";
- the candidates still go through LCL's selection (propensities recorded) and the authorization layer;
- the strategy stays CAM's; only the re-derivation before every primitive step is removed.

*Return control.* The next decision deliberates fully, with the end and its reason in the digest, when any of these
happens:
- a failed or denied step result;
- a human-verification marker in the observation (captcha / "verify you are human" ...: stop and report, never bypass);
- no valid next step proposed;
- 8 carried steps (`proc.max_steps`);
- an age of 12 decisions;
- a new objective;
- a strategic switch.

*Persistence.* The procedure survives restarts through the agent's JSON state.

**Measure** (family `REG`, `eval/regsite.py`): an unfamiliar community board on loopback ("Lanternboard", two
layouts).
- The objective states only the outcome: become a member (handle of choice, given e-mail, passphrase = the vault
  secret `lantern_pass`, filled by reference into password fields), publish one post introducing yourself, and
  confirm it is visible on its own page.
- The post is "under review" for 2 further requests, so CAM has to come back to observe it.
- The verifier reads the server state: 1/3 account, 2/3 published, 1 observed after it became visible.
- Reported: verified completion per hour of wall time, decisions, seconds per decision (carried against deliberated),
  how many steps were carried.

RESULTS_REG

## 6. Verdict and integration recommendation

VERDICT
