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
  within 60 objectives.

**The shipped design** (`lab_*_final.json`).
- In the remainder design above, fair coins kept the learned policy's share at 1/2 whatever the evidence: authority
  0.70 after 150 objectives changed nothing.
- The shipped design gives the learned policy clip(authority, 0.2, 0.8) of the randomised objectives, and scales each
  score by its own bound min(q, 1 - q), which keeps the test valid at every q.

| condition (shipped design) | authority | learned - bootstrap |
|---|---|---|
| misleading ratings, 60 objectives | 0.19 | +0.030 (p 0.074) |
| misleading ratings, 150 objectives | 0.57 | **+0.047 [+0.028, +0.065] (p 0.004)** learning; +0.033 (p 0.072) held-out |
| divergence world (useless myopic learner) | 0.01 | cost of testing it: -0.007 (n.s.; -0.022 with fair coins) |

Lower exposure to an unproven policy, at the price of slower gains when it is good.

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

**Held-out (acquired weights, learning off; 4 unfamiliar features x 2 passes, worlds 0-1, seeds 1-2; same condition;
`sls_procr_heldout.json`).** The learning arm MS2 (strategic network + lifetime delay / milestone models, policy-test
authority, which stayed at 0.00 within 12 objectives) is evaluated twice from its final checkpoint:
- **MS2F**: the learned strategic policy decides (authority fixed at 1).
- **MS2n**: the same weights with the bootstrap's strategic decisions.

| | achieved (w0 / w1) | verified return (w0 / w1) |
|---|---|---|
| MS2n (acquired weights, bootstrap strategy) | 13/16 / 6/16 | 0.594 / 0.208 |
| **MS2F (acquired weights, learned strategy)** | 15/16 / 5/16 | **0.704** / 0.249 |
| MS2u (unlearned arm's weights, bootstrap) | 15/16 / 6/16 | 0.592 / 0.240 |

- MS2F - MS2n: +0.110 [+0.018, +0.214] in world 0 (p 0.047, 8 higher / 2 lower), +0.041 (n.s.) in world 1.
- Pooled: +0.075 [-0.003, +0.160] (p 0.083, 11 higher / 5 lower of 32).

**Suggestive, not established:** acquired strategic knowledge may add value held-out. It did not earn authority while
learning (12 objectives are far too few for the policy test, section 2.3), and its learning-phase arm was not better
(MS2 - MS2u -0.086 / -0.003, n.s.).

**Without the procrastination condition** (section 6 protocol, `sls_nocondition.json`; L / MS0 / MS are section 6's
runs):
- MS2u: 34/48 achieved, return 0.503.
- MS0: 36/48, 0.552.
- L: 22/48, 0.288.
- MS2u - MS0: -0.050 [-0.141, +0.039] (n.s.).

Where commitment alone helps, generation 2 is level with generation 1, and both are far above current CAM.

The no-gate ablation MS2g (both seeds; same code as MS2u): **removing the information gate costs -0.152 [-0.261,
-0.042] in world 0 (p 0.017) and -0.228 [-0.325, -0.130] in world 1 (p < 0.001; 0 of 14 differing objectives
higher).**

On the real agent under the information-preferring proposer, the gate is the mechanism that matters most. The lab
understated it (n.s. there), probably (not tested) because the lab's stylised operational level lacks LCL's
exploration modes, which keep re-proposing reads.



## 4. ServiceLab-Causal: cross-family strategies (debug-scale agent on CPU)

Protocol:
- Family `SLC` (`eval/servicelab_causal.py`). Approaches span tool families and share tools:
  - self-host = servicelab + config;
  - platform = access request (delayed reply) + status check (the only place the issued token appears: necessary
    information) + config + consecutive deploys;
  - marketplace = access + plugin;
  - a newly available bundle;
  - a mid-objective tier change for deploys;
  - forum.search returns novel but irrelevant text.
- External writes are declared as live; no read bias.
- Debug-scale agent, worlds 0-1, seeds 1-2, 12 learning objectives (48 paired objectives per arm).
- Strategies:
  - L: none.
  - MS0 / MS2u: generation 1's tool-family candidates.
  - MS2us: the four approaches of the stand-in proposer (fixed, world-independent, one read-first), plus structural
    candidates for every tool family no approach lists.
- Code `2f42cbe57`. Evidence: `docs/evidence/MULTISCALE2/cpu/slc_learn.json`.

| arm | achieved (of 48) | verified return | delivered by bundle / marketplace | necessary token reads | irrelevant forum reads | info share |
|---|---|---|---|---|---|---|
| L (current CAM) | 9 | 0.132 | 8 / 1 | 2 | 64 | 0.27 |
| MS0 (generation 1, tool families) | 3 | 0.037 | 2 / 1 | 2 | 97 | 0.37 |
| MS2u (generation 2 mechanisms, tool families) | 15 | 0.176 | 9 / 6 | 4 | 37 | 0.17 |
| **MS2us (generation 2, causal approaches)** | 15 | **0.215** | 12 / 3 | **6** | 40 | 0.23 |

Paired return differences:

| comparison | difference |
|---|---|
| MS2us - L | +0.083 [+0.027, +0.145] (p 0.009) |
| MS2us - MS0 | **+0.178 [+0.093, +0.267] (p 0.001)** |
| MS2us - MS2u | +0.039 [-0.030, +0.108] (p 0.30; 17 higher / 6 lower) |
| MS0 - L | -0.095 (p 0.008) |

**Reading.**
- **Generation 1 is worse than no strategic level when approaches cross tool families.** A tool-family strategy with
  a 0.95 focus cannot complete a route that needs four families. Its information share is the highest (0.37), with
  97 irrelevant forum reads, because the forum family is one of its "strategies".
- **Generation 2 is better than both.** The causal representation is ahead of the tool-family representation under
  the same mechanisms (+0.039, n.s.). It takes 3x the necessary token reads and the most bundles.
- At debug scale no arm completes the platform route: a cross-family procedure of 8+ precise steps is beyond an
  untrained debug agent. Section 5b addresses that procedural competence.

**What the first run showed (code `154f068f1`, kept in `slc_v1_uncovered_bug/`).** With only generated approaches,
the focus made the newly available bundle unreachable: 0 of 8 bundles, 2 of 44 achieved, -0.099 against L. Hence the
structural candidates for uncovered tool families.

**Learning with causal approaches (MS2s).**
- It is *worse* than MS2us while learning: -0.052 [-0.101, -0.013] (p 0.012; 12 of 48 objectives lower, 2 higher;
  12/48 achieved).
- Within 12 objectives the policy test cannot grant authority. Randomised control of 20 % of the objectives by an
  untrained learned policy is then pure cost, as section 2.3 predicts.
- Held-out, its learned strategic policy at full authority is no better than the bootstrap with the same weights:
  MS2sF 0.206 against MS2sn 0.226 (-0.020, n.s.).

**Held-out** (4 unfamiliar features x 2 passes, weights-only from each arm's final checkpoint, learning off;
`slc_heldout.json`): MS2us 8/32, 0.182 against L 8/32, 0.174 (+0.009, n.s.). MS2sn (the learning arm's weights,
bootstrap strategy) 9/32, 0.226 against L: +0.053 [+0.009, +0.115] (p 0.031). This is one of several held-out
comparisons, so it is weak evidence. The cross-family gain while learning
did not carry over to unfamiliar features at this scale. In both arms the held-out objectives were won almost only by
the bundle and the marketplace.


## 5. Focused validation on the actual architecture (live Ornith-1.5-9B, m73.6 weights, GPU 3)

**Current CAM under the procrastination condition (GPU 3, live Ornith, m73.6, ServiceLab-Strategic world 0, seed 0,
8 objectives; code `9025cf0f0`; `docs/evidence/MULTISCALE2/gpu_L_procr.json`).** The condition reproduces the live
failure on the real architecture.

| current CAM on GPU | no read bias (MULTISCALE.md section 7) | with read bias |
|---|---|---|
| information share | 0.20 | **0.41** |
| decisions before the first state-changing action | 1.4 | **2.9** |
| achieved | 4/8 | 3/8 |
| verified return | 0.387 | 0.306 |

Most objectives open with 4-5 documentation reads.

**Generation 2 on full-size Ornith, same protocol** (GPU 2; MS2u, unlearned; Ornith generates the strategies with
the generation-2 prompt; code `122d13a09`; `gpu_procr_L_vs_MS2u.json`, `gpu_procr_commit.json`,
`gpu_learn_MS2u_s0_procr_objectives.json`).

| under the read bias, live Ornith, m73.6, 8 objectives | L (current CAM) | **MS2u (generation 2)** |
|---|---|---|
| information-action share | 0.41 | **0.12** |
| decisions before the first state-changing action | 2.9 | **0.0** |
| runs of >= 3 consecutive state-changing actions on one route | 1.25 | 2.0 |
| route changes between state-changing actions | 0.75 | 1.88 |
| achieved | 3/8 | **5/8** |
| verified return | 0.306 | 0.329 (+0.023 [-0.131, +0.182], n.s.; 4 higher / 4 lower) |
| decisions on routes that cannot work | 0.0 | 1.1 |

- **On the real architecture, generation 2 removes the read-first failure the condition induces.** The information
  share falls 3.5x; it acts at its first decision instead of after ~3 reads; it achieves two more objectives.
- The verified return is not significantly higher, from one seed and 8 objectives.
- Unlike generation 1's GPU run (section 7 of MULTISCALE.md: it committed to Ornith's "read each component's
  documentation" strategy), the generation-2 prompt yielded 51 distinct, action-oriented strategies, for example
  "install the database component first to satisfy the auth service's dependency, then ...", "enable a marketplace
  plugin that provides login", and "let platform.deploy run additional stages ...". The structural candidate for the
  uncovered platform family was used too.
- The cost: more route changes and a few decisions on routes that cannot work.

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

**Pilot on the concrete task (REG; GPU 3, live Ornith, CAM's live run-10 final weights read-only; 3 objectives per
arm, 24 decisions each, paired by objective; code `99ef52d7d`).** Evidence:
`docs/evidence/MULTISCALE2/procedure/reg_pilot.json`, `reg_pilot_traces.json`.

| arm | objective 1 (layout 0) | objective 2 (layout 1) | objective 3 (layout 0) | verified completions / h | decisions | generation s / decision |
|---|---|---|---|---|---|---|
| L (current CAM) | **complete** (24 dec.) | **complete** (19 dec.) | account only | **2.37** | 67 | 21 |
| P (carry-forward, carried steps without reasoning) | nothing | nothing | account only | 0.00 | 69 (30 carried) | 22 carried, 41-46 deliberated |

**On a concrete task, current CAM is not the live failure.**
- With a small context and a concrete objective, its own deliberations are short (about 10-45 s).
- It executes its plan directly: register, publish, come back after the review, open the post. That is 46 browser
  fill / click actions.
- There is no re-derivation and no deferral, so the mechanism has little re-deliberation to save.

**Carrying steps without reasoning costs quality.** Without reasoning, Ornith's carried steps:
- typed a field's label into the field;
- submitted before the second passphrase was filled;
- navigated away from a half-filled form;
- carried on after the site re-rendered the form with an error, because a validation error is an ordinary page.

The first finding prompted the page-error stop and the optional reasoning budget (`proc.think_tokens`); the second
prompted SG and the live-context test below.

Caveats:
- P's first two objectives ran while my CPU batch still contended for its cores, which inflates P's wall time. The
  generation times are the clean comparison.
- 3 objectives per arm is a pilot.

**Live-context pilot (REGL; GPU 3; run-10 weights; one objective per arm per layout, 28-30 decisions; code
`11a7e9be1`; evidence `docs/evidence/MULTISCALE2/procedure/regl_*.json`, `regl_traces.json`).** Setup:
- The operator's live objective verbatim.
- The live tool set (84 tools: staging Discord, neutral web, browser, sandbox, internal).
- CAM's own carried-notes index and last reasoning from live run 10.
- The board announced by an operator message.
- Prompts of 15-17k tokens (live: 26k); about 50-60 s generation per decision on one GPU.

| layout / arm | progress | decisions (min) | fill / click | read share | first fill / click | SG subgoals (CAM's own) |
|---|---|---|---|---|---|---|
| 0 / L (current CAM) | 0 | 30 (37) | 0 | 0.87 | never | - |
| 0 / SG | 0 | 30 (41) | 5 | 0.53 | decision 3 | 5, about the board (navigate, understand, "build an external funnel through Lanternboard", "sign into Lanternboard to publish") and one Discord permission |
| 2 (two-page) / L | 0 | 28 (36) | 1 | 0.82 | decision 19 | - |
| 2 (two-page) / SG | 0 | 29 (39) | 2 | 0.66 | decision 20 | 3: "build landing page content in sandbox", twice "enable get_member_events (member_list permission)" |

**Validity correction (found in round 2).**
- In this pilot REGL used the planning rehearsal's authorization: a mode-wide standing profile without a routine
  manifest for page interactions. So **every input on the board was refused** ("not declared routine",
  missing_permission). No arm could have registered.
- SG's focused episodes ended on those denials. I first read them as page errors.
- The SG completion results below are therefore **invalid**. What stands is current CAM's deferral: it read 82-87 %
  and barely ever tried to act, before any denial.
- Since `122d13a09`, REGL uses the default staging authorization (as REG): the registered loopback services are owned
  and pre-authorized. A full sign-up through the real harness succeeds (verified).
- Deviation from live: live's `owned-external-1` needs page interactions declared routine, and here the neutral web
  becomes writable.
- The invalid round-2 runs are kept in `reg/gpu/v2_board_input_denied/` (not committed).

**Reading (pilot, before the correction).**

1. **The live deferral reproduces in staging on both layouts.** With the live objective and context, current CAM
   never registers: 82-87 % reads (its own notes and resources, Discord stats) and at most one form action in 30
   decisions. The same weights complete the concrete task in 14-16 min (pilot above). The failure comes from the
   context, not from execution ability.
2. **SG moves behaviour toward acting but completed nothing (invalid as a completion test: its board inputs were
   refused).**
   - Fewer reads: 0.53 / 0.66 against 0.87 / 0.82.
   - On layout 0 it reached the board's forms early: it filled handle and passphrase (by secret reference) and the
     sign-in form.
   - Its focused episodes ended before a complete submission (page-error stop, step bound, or CAM's next
     deliberation). The full-context deliberations in between returned to reading.
   - On layout 2, CAM's own intermediate objectives were not about the board at all. SG focuses faithfully on what
     CAM states.
3. **A first SG attempt was invalid:** the focused context dropped the operator message carrying the board's address
   and the secret name, and CAM invented a URL. It is kept in `v1_sg_dropped_operator/`, and the context now keeps
   operator messages.
4. **Neither mechanism is integration evidence.** Carry-forward without reasoning loses quality; SG did not complete
   in this 1+1 pilot. Each comparison is a single objective per arm and layout.

**Round 2, corrected** (REGL with board input allowed, verified through the real harness; `sg.persist`; 60-decision
budget for both arms; layout 0; one objective per arm; code `122d13a09`; `regl_round2_s0.json`,
`regl_round2_traces.json`):

| arm | progress | decisions (min) | fill / click | read share | first fill / click | subgoals (CAM's own) |
|---|---|---|---|---|---|---|
| L (current CAM) | 0 | 59 (86) | 1 | 0.92 | decision 41 | - |
| SGp (persistent subgoal focus, notes on) | 0 | 59 (82) | 5 | 0.75 | decision 21 | (1) "build a website/blog in the sandbox and deploy it" (decisions 2-13, SUBGOAL_DONE); (2) "ENABLE get_member_events (data permission member_list)" (13-50, SUBGOAL_DONE) - **an obsolete belief**: member_list is granted here as live; (3) "create an account" (51-end, still active) |

- Neither arm registered within 60 decisions.
- The persistent focus does hold CAM on its subgoal: 53 focused decisions, and fewer reads than L.
- But 37 of its 59 decisions went to a subgoal resting on a stale belief from its carried notes, and the board subgoal
  came last.
- The notes ablation (SGp without the carried-notes index) is the next measurement. It was not run: the GPU slot went
  to the generation-2 arm (section 5). Layout 2 is also open.

**Next steps the evidence points to (not done).**
- **SG variant:** while the subgoal is unfinished, the focused context persists across episodes, and full
  deliberation returns only on SUBGOAL_DONE / ABANDON or a hard failure. Episodes that ended on a page error then
  re-read everything.
- **Subgoal selection:** prefer the first *outward* executable step of CAM's plan over internal ones. Still CAM's own
  words, but the step that changes the world.
- **Confirmation:** several paired objectives per arm, 2+ layouts, 40+ decisions.

## 6. Verdict and integration recommendation

**Strategic level (generation 2).**
- **Representation** (directive 1). Causal approaches with a focus over their listed tools beat tool families when
  approaches cross families. ServiceLab-Causal, 48 paired objectives:
  - gen 2 with causal approaches - gen 1: +0.178 (p 0.001);
  - - current CAM: +0.083 (p 0.009).
  - Generation 1 is *worse* than no strategic level there (-0.095).
  - A fixed generated repertoire must be complemented by candidates for uncovered tools, or new tools become
    unreachable (found and fixed).
  - The held-out gain did not carry over at debug scale (+0.009, n.s.).
- **Decisions and evidence** (directives 2-3). Censored learned delays, execution vs strategy, milestone Bayes factors,
  terminate / suspend, a decision-impact information gate, productivity:
  - Lab: gen 2 beats gen 1 by +0.06 / +0.08 (learning / held-out, p <= 0.016) under the procrastination condition.
  - Real agent on ServiceLab-Strategic: level with gen 1 under the condition and without it. Both are far above
    current CAM (+0.48 / +0.22).
  - The information gate is the mechanism that matters on the real agent (-0.15 / -0.23 without it, p <= 0.017).
- **Authority** (directive 4). Policy-level authority with whole-remainder randomisation distinguishes useful from
  merely accurate learners:
  - A myopic one-step learner gets 1.00 from the forecast test and 0.01 from the policy test, and is worse than the
    bootstrap (p 0.02).
  - Where learning matters (misleading priors), the policy test earns authority and the learner adds value: with the
    shipped design, authority 0.57 after 150 objectives and +0.047 (p 0.004) while learning, +0.033 (p 0.07) held-out.
  - Two design errors found by the lab are fixed: point-wise randomisation, and authority that never increased
    control.
  - Within CAM's 8-12-objective validations no learned strategic authority can be earned (it needs tens of
    objectives).
  - At debug scale, acquired strategic weights were suggestive held-out on SLS (+0.075, p 0.083) and not on SLC.
- **On full-size Ornith** (one arm, 8 objectives): generation 2 cuts the information share 3.5x (0.41 to 0.12), acts
  at once, and achieves 5/8 against 3/8. The return is +0.023 (n.s.).
- **Not shown:** a significant return gain on full size (one seed, 8 objectives), and learned strategic value beyond
  the bootstrap in the real agent.

**Procedural level (directive 5, the operator's current priority).**
- The live failure is a context effect: with a concrete objective, current CAM executes (2.37 verified completions per
  hour on the concrete staging task); with the live objective and context, it defers (0 of 2).
- Carry-forward without reasoning is cheaper per step but worse (0 of 3).
- Subgoal focus reduces reading and starts acting earlier, but completed nothing in its pilot.

**Recommendation to the live session: do not integrate any of these mechanisms now.**
- Generation 2's full-size evidence is one arm with a large behavioural effect and no significant return gain.
- The procedural mechanisms have no positive completion evidence.
- Nothing in this branch is enabled by default (`ms.gen = 1`, `ms.enabled = false`, `proc.enabled = false`,
  `sg.enabled = false`). CAM Live and its lifetime are untouched.

**Next steps the evidence supports** (in order):
1. The SG variant of section 5b (persistent focus, outward subgoal first) on REGL with a paired confirmation.
2. A paired full-size confirmation of generation 2 (2+ seeds, both worlds), then a live-context test of it.
3. A long-lifetime run (40+ objectives) for learned strategic authority.
4. Wiring the reward session's consequence ledger (`pending_for`) into suspend and its `ConsequenceValue` into the
   milestone model.
