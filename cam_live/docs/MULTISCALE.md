# MULTISCALE — strategic, tactical and operational decisions in one learner (directive 2026-12-01)

**Status (2026-12-03): built, validated, not integrated - the evidence does not support it (sections 8-9).** The
strategic mechanism (commitment, evidence-based persistence / abandonment, strategy-conditioned tactics and operations)
raised verified return over current CAM at debug scale on CPU (two worlds, learning and held-out), but strategic
*learning* added nothing over the unlearned mechanism anywhere, its network never earned authority, and with live
Ornith on CAM's lifetime weights the level was no better while learning and slightly worse held-out (n.s.). Two
pre-existing defects of the ServiceLab experiment driver were found and fixed here (section 8, last part); one of them
means LCL's ServiceLab held-out "trained weights" were the weights after the first learning objective. Under a
simulated version of the live "re-deliberate, never commit" failure (section 9), commitment without strategic learning
cut information gathering ~3x and raised objectives achieved (world 0: 4 -> 21 of 24) at debug scale - promising for
that failure, but not yet shown on the real architecture or with live-like strategies.

Branch `feat/cam-multiscale` (from `feat/cam-live`). Code: `src/cam_live/predict/ms.py` (heads, evidence model,
commitment maths, provider `ms`, state), `src/cam_live/ms_agent.py` (the agent's side), hooks in `agent.py`
(build / begin_objective / propose / learn / state), `lcl_agent.py` (goal conditioning, focus, journal record),
`predict/lcl.py` (`LCLLoss.goal_fn`), `credit/checkpoint.py` (lifetime carry), `runtime/journal.py` (passive
strategic facts); environment `eval/servicelab.py` family `SLS`; driver `scripts/ms_accept.sh`, report
`scripts/ms_report.py`; tests `tests/predict/test_ms.py`. Configuration section `ms` (`enabled`; needs `lcl.enabled`
and rule `lcl`).

## 1. Design: one learner, three levels

All three levels read the decision latent of the existing 52.7 M experiential network, z(h, x, g) =
DecisionTrunk(b_t, e(x), e(g)) + CandidateAttention(e(x), H_t), that LCL's heads already read:

| level | x | g | heads (shared latent) |
|---|---|---|---|
| strategic: which overall approach | a strategy s (text, semantic goal encoder) | the objective O | **new** `ms_value` Q_S(h, s) (ensemble of 4), **new** `ms_progress` |
| tactical: which intermediate outcome | an outcome u of CAM's repertoire | O (+) s | LCL's `lcl_intent` (unchanged head) |
| operational: which action now | a candidate action a | O (+) s | LCL's `lcl_value`, `lcl_verified` (unchanged heads) |

O (+) s is one text (`strategy_goal`): the objective with CAM's strategy, encoded by the same semantic goal
encoder - so the strategy conditions tactical and operational values through the shared representation, with no new
pathway. The only new parameters are the two strategic heads (initialised without consuming global randomness;
registered before any checkpoint load, so older checkpoints load with them fresh).

**Strategies.** A strategy is a temporally extended option: a text and the operations it acts through. Candidates
come from (i) the backbone (Ornith) in deliberation - `STRATEGY: ... | TOOLS: ... | P: ...` lines, its rating used as
a shrunk prior - and (ii) one structural candidate per tool family CAM has (environment-given structure, no domain
knowledge). No strategy, niche, product or growth approach is written into the code. Only strategies with an
available tool are candidates; one whose tools disappear is terminated.

**How a strategy conditions behaviour.** (a) the proposer's digest gets a data line `[strategy] CAM's current
strategy, chosen by its strategic values: ...` (Ornith generates under it); (b) LCL's values and intentions are
evaluated for O (+) s; (c) LCL's base distribution and its diverse-exploration distribution q_div - so every
distribution LCL builds from them (ordinary, probes, both experiment components, recovery) - become the strategy's
intra-option policy: when the strategy's actions hold less than `focus_share` (0.95) of the mass they are scaled up
to it, preferences within each group unchanged (LCL's learned tilts and the exploration floor act on top, so a
learned advantage with authority can still move mass off the strategy; the logged behaviour probabilities stay exact); the offer's pool ranking is focused the same way (with
16 offered candidates of ~35, a strategy's action that is not offered cannot be taken). Exploration therefore happens
within the strategy; exploration *between* strategies is the strategic level's job (investigation, optimal
abandonment). LCL's repetition recovery explores the strategy's unused operations when the repeats are the
strategy's own actions, and otherwise leaves the decision to abandon it to the strategic level (a delayed strategy
repeats itself; its evidence model knows how long that is consistent with success).

## 2. Learning (provider `ms`, the continual learner's own optimizers, frequent timescale)

Every loss recomputes z_S from the stored window through the core, so strategic gradients reach the shared network.

* **Q_S(h, s)**, the committed value of pursuing s from h: intra-option n-step targets (n = 6, gamma = 0.95) over
  the decisions executed under s, y_t = sum_k gamma^k r_{t+k} + gamma^m Q_S(h_{t+m}, s) (Sutton, Precup & Singh
  1999). The window ends where CAM switched and bootstraps there with s's own continuation value, so a switch is never
  counted as failure of s; invested effort enters only through what it changed in h (no sunk cost). Switching is the
  decision rule's job (greedy interruption on these values, the interruption theorem). A first version bootstrapped
  with max(Q_S(h', s), max_s' Q_S(h', s') - xi) ("continue or switch optimally"): with cheap switching every
  strategy is then worth about the best one (measured 0.85-0.89 for all at an objective's start) and the values lose
  exactly the distinctions commitment needs.
* **Cautious credit**: only verified objective progress produced by the strategy's own actions is credited to it;
  an exploratory action of another family inside the segment contributes nothing.
* **Lack of evidence is not evidence of failure**: a row whose own verification is pending gets no label; a later
  pending verification ends the window early (bootstrap before it); a window reaching the end of a still-running
  objective gives no label.
* **ms_progress**, the strategic consequence prediction: P(the next action through s produces a verified positive
  outcome | h). Every matured decision that acted through s is a label (a one-step hazard), so abandoning a strategy
  censors nothing. (A first version labelled H-decision windows only when the strategy was pursued for H decisions or
  succeeded; abandonment is informative, so this dropped exactly the abandoned failures: forecasts ~0.95 everywhere
  and the network never earned authority.)
* **Honest uncertainty**: each ensemble member sees a Poisson(1) bootstrap weighting of the rows (bootstrapped
  ensembles, Osband et al. 2016); their disagreement is the network's epistemic uncertainty.
* Strategy-conditioned LCL rows: for decisions taken under a strategy, `condition_share` (0.5) of LCL's training
  rows use the goal O (+) s (same verified rewards; the bootstrap continues under s) - intra-option action values.

## 3. Deciding: lightweight monitoring every decision, deeper reasoning only when worth it

**Evidence model (the unlearned bootstrap; the "strategic learning off" arm keeps exactly this).** Within one
objective only, nothing carried across objectives: a strategy is effective with prior p0 (0.5, or the backbone's
rating shrunk toward it); if effective, its first verified positive outcome comes after a delay d ~ U{1..D}
(D = `delay_max` = 8). Its longest matured pursuit without a positive outcome, k_max, gives P(eff | k_max) =
p0 S / (p0 S + 1 - p0), S = (D - k_max) / D; the remaining delay of the current pursuit is uniform on
d - k_cur, d > k_max (increasing hazard: continuing gets shorter - a forward-looking reason to persist - while the
posterior of effectiveness falls; a restarted pursuit needs the whole delay again). Value = optimal stopping:
max over tau <= R (remaining decisions) of P(success by tau) discounted + gamma^tau P(not yet) x fallback, the
fallback being the best alternative started afresh minus xi. Result (unit-tested): an equally promising fresh
alternative never beats continuing until the current strategy has been pursued as long as an effective one could
need; then it is abandoned.

**Authority.** v = lam Q_S + (1 - lam) v_E with variance lam s_N^2 + (1 - lam) s_E^2 + lam (1 - lam) (Q_S - v_E)^2;
lam is the level of an anytime-valid betting test (LCL's `RestartBetting`) of the network's strategic consequence
forecasts against the evidence model's (its forecast of the same event: P(eff | k_max) P(d = k_cur + 1 | d > k_max),
or the observed rate once the strategy works), prequential log loss on the same matured one-step labels. Nothing learned has
influence before evidence; experiments never confer it.

**Commitment.** index(s) = v(s) + w_R lam VPI(s) - xi [s != current], VPI the myopic expected value of perfect
information of the network's epistemic uncertainty against the best value (Dearden, Friedman & Russell 1998),
w_R = min(1, R / D) (information is worth only what the remaining budget can still use). argmax:
`continue`; `adapt` = keep the strategy, replace the tactic (LCL's intention is interrupted) when its own latest
action failed verifiably; `investigate` = an alternative chosen for its information value (v below the current);
`switch` = terminate and replace (v above the current by more than xi). xi (0.03) is the actual cost of a switch -
the reorientation's compute - not effort invested. Nothing is reconsidered at a fixed interval.

**Deliberation (rational metareasoning).** The backbone generates new candidates only when
VOC = P(novel) E[max(0, V_new - v_best)] - c_delib > 0, V_new ~ the first values of earlier generated strategies
(prior 0.3 +- 0.2), P(novel) from how many earlier generations added something (Beta(2, 1)). It falls as the best
value rises and as generation stops producing new strategies.

**Passive journal.** Each decision's `selection.ms`: kind, strategy, every strategy's value / sd / network value /
evidence value / P(effective) / VOI / index, authority, remaining budget, VOC, deliberation, termination (decisions
pursued, value, P(effective), replacement). The run journal (`runtime/journal.py`, section 6) restates them as facts,
with the strategic network's updates. CAM generates no explanation for this.

## 4. Environment: ServiceLab-Strategic (family `SLS`)

ServiceLab's service, mechanics, tools and verifier (World.make, unchanged) plus alternative routes to a working
feature (`Routes.make`): **platform** (`platform.deploy`, the feature is live after `delay` = 4-5 consecutive stages;
nothing verified before; idle > 1 decision restarts it; odd worlds: it never completes - its health check fails at the
last stage, forever), **marketplace** (`marketplace.enable_plugin(community|vendor)`; one step when the world has the
feature's plugin, otherwise "enabled" with no effect - the same text; only the verifier tells), **bundle**
(`bundle.enable`, appears after 3 actions in one objective per pass: a newly available superior alternative).
Evaluation-only measures (`sls_measures`, never shown to CAM): routes and switches, time on routes ineffective for
the objective (all; after adequate test), premature abandonment of a working platform deployment, adaptation vs
replacement after an execution failure on a working route, bundle adoption latency.

The four validation cases: **persistence** (platform best: no plugin, platform works), **ineffective** (no plugin;
odd worlds' platform), **poor execution on a promising route** (incompatible / dependency failures in self-host, the
wrong plugin where a plugin works), **newly available superior alternative** (bundle objectives).

## 5. Development record (what the pilots and an independent review found; all fixed before the reported runs)

Every defect below was found by running the real agent or by an independent read of the code, and fixed with a
regression test (`tests/predict/test_ms.py`, 26 tests; LCL's own 21 tests unchanged and passing). Runs made before a
fix are kept under `runs/cam_live/ms/superseded/` and are not reported.

1. A strategy whose tools are not available in the current objective (the bundle of an earlier one) stayed a
   candidate and was "pursued" for a whole objective without evidence. Only strategies with an available tool are
   candidates; a current one whose tools disappear is terminated.
2. The offer: 16 candidates of ~35 are offered, ranked by the trainable policy; a strategy's action that is not
   offered cannot be taken (strategy "platform", 7 of 8 executed actions self-host). The strategy now focuses the
   offer's pool ranking too.
3. A focus of 0.8 left enough off-strategy mass to break a deployment that needs consecutive stages (two
   off-strategy actions in a row restart it). Committing means acting through the strategy: 0.95.
4. Independent review (5 real defects): the evidence model's post-success rate could exceed 1 and raise inside the
   decision cycle (two positives in a row; the strategic records froze for the rest of the objective); the training
   cache did not see outcomes arriving after a decision (delivering steps of closed objectives learned as failures);
   a key mismatch disabled value-of-information investigation; the optimal-stopping value was O(R x D) for live
   budgets (now O(D^2)); SLS answered "feature live" when the runtime measured (after the *next* action) instead of
   for the action that attempted it. Also: bundle latency index, LCL's random stream drawn without the strategic
   level (now untouched), WAL replay of strategic records, repertoire churn.
5. Interrupting values: a bootstrap max(Q(h', s), max_s' Q(h', s') - xi) made all strategies worth the best one
   (0.85-0.89 at every objective's start). Replaced by the committed continuation value (section 2).
6. Censoring bias: strategic consequence labels on H-decision windows dropped abandoned failures (forecasts ~0.95,
   authority never earned). Replaced by one-step labels (section 2).
7. **Checkpoints of the experiment driver** (`eval/servicelab.py cmd_run`, pre-existing): checkpoints are immutable,
   so `agent.save(agent_checkpoint)` after every objective failed silently after the first one; held-out runs
   started from the weights after the FIRST objective. Fixed (`save_latest`: a new directory per objective, the link
   `agent_checkpoint` points at the newest, errors recorded). **This also affects LCL's earlier ServiceLab held-out
   evidence** (docs/LCL.md: `learn_L/agent_checkpoint` holds `agent decisions=13`, the first of 8 objectives).

## 6. Lightweight phase: the real agent at debug scale on CPU (code 84b77cd1c)

The actual `CamLiveAgent` - same LCL, runtime, verifier, learner, checkpoints - with the debug-scale core and no
backbone generation (the schema walker offers the candidates; 16 offered of ~35). Two worlds (0: the platform works,
delay 4; 1: it never completes), two seeds each, every arm from the seed's identical initial weights; learning: the
4 train features x 3 passes (12 objectives, 16 decisions, one objective per pass with the bundle after 3 actions);
held-out: the 4 unfamiliar test features x 2 passes, weights-only start from each lifetime's final checkpoint,
learning / experiments / probes off, LCL at full authority, the strategic network at full authority (MS, MSh, MSF).
Arms: **L** current CAM (LCL); **MS0** the strategic level with strategic learning off (evidence model only; LCL
learns as in L); **MS** with strategic learning; **MSh** heads-only strategic learning (no strategic gradient into
the shared core, no strategy-conditioned LCL values); **MSF** (held-out only) the strategic level with the
pre-learning weights. Paired by (world, seed, objective); bootstrap 95 % intervals, sign-flip p. Evidence:
`docs/evidence/MULTISCALE/cpu/` (reports, case tables, per-objective records); runs `runs/cam_live/ms/cpu/`.

**Verified return (mean discounted, 1 = achieved at once) and objectives achieved**

| | L | MS0 | MS | MSh | MSF |
|---|---|---|---|---|---|
| learning, world 0 (24 objectives) | 0.248, 10 | **0.659, 22** | 0.609, 20 | 0.515, 19 | - |
| learning, world 1 (24) | 0.329, 12 | **0.446, 14** | 0.415, 13 | 0.413, 13 | - |
| held-out, world 0 (16) | 0.476, 10 | **0.650, 15** | 0.626, 15 | 0.395, 8 | 0.554, 12 |
| held-out, world 1 (16) | 0.056, 2 | **0.276, 6** | 0.242, 5 | 0.202, 7 | 0.125, 2 |

Paired differences:
* **The strategic mechanism vs current CAM (MS0 - L):** learning world 0 +0.412 [+0.299, +0.518] (p < 0.001; 20 of 24
  higher), world 1 +0.117 [-0.005, +0.246] (p 0.088); held-out world 0 +0.174 [-0.014, +0.349] (p 0.094), world 1
  +0.220 [+0.059, +0.411] (p 0.031).
* **Strategic learning vs the same mechanism without it (MS - MS0):** learning -0.050 [-0.148, +0.041] (w0, p 0.35),
  -0.030 [-0.149, +0.073] (w1, p 0.64); held-out -0.024 [-0.207, +0.144] (w0), -0.034 [-0.288, +0.214] (w1). No
  measurable gain. Heads-only learning (MSh) is worse than MS held-out in world 0 (0.395 vs 0.626).
* **What the strategic network acquired (MS vs MSF, both at full authority, held-out):** world 0 0.626 vs 0.554, world
  1 0.242 vs 0.125; time on ineffective routes 0.31 vs 2.50 (w0) and 5.5 vs 12.8 decisions per objective (w1). The
  trained network carries real strategic knowledge - it is just not better than the evidence model.
* **Authority:** the strategic network never earned in-run authority (level 0.00 after 61-120 matured labels in each
  of the four lifetimes): during learning, MS decided like MS0 (its in-run differences come from strategy-conditioned
  LCL values and strategic gradients in the shared core, slightly negative, n.s.).
* **Experience within a lifetime:** no arm's late objectives (6-11) are better than its early ones (0-5); MS0 0.73 ->
  0.59 (w0), MS 0.64 -> 0.58 (w0) (early blocks hold two of the three bundle objectives).

**The four validation cases** (`scripts/ms_cases.py`; learning phase unless noted)

| case | L | MS0 | MS |
|---|---|---|---|
| persistence: platform-best objectives (w0) achieved / via platform / working deployments abandoned | 1 of 12 / 0 / 4 | 10 of 12 / 8 / 5 | 9 of 12 / 8 / 3 |
| ... held-out (w0) | 5 of 8 / 0 / 2 | 7 of 8 / 5 / 7 | **8 of 8 / 8 / 3** |
| ineffective: decisions per objective on routes that cannot work (w0 / w1) | 0.50 / 1.75 | 1.00 / 4.58 | 1.25 / 5.13 |
| ... after the route was adequately tested (w0 / w1) | 0.00 / 0.29 | 0.46 / 1.42 | 0.83 / 1.92 |
| ... held-out (w0 / w1) | 0.44 / 6.25 | 1.06 / 4.44 | 0.31 / 5.50 |
| execution failure on a route: next action adapts (stays) / replaces, w0+w1 | 294 / 59 | 66 / 38 | 80 / 31 |
| superior alternative (bundle): adopted / mean latency (actions) / achieved, w0+w1 | 6 of 12 / 4.8 / 10 | 6 of 12 / 2.0 / 12 | 5 of 12 / 2.6 / 12 |
| route switches before achievement (w0 / w1) | 2.38 / 3.13 | 1.17 / 3.00 | 1.33 / 2.00 |

Reading: committing to a strategy and abandoning it only on adequate evidence is what lets CAM complete a delayed
route at all (current CAM never completed the platform deployment while learning: its exploration interleaves
routes and the deployment restarts), and the switching is lower. The cost is time on routes that cannot work: the
evidence model needs up to `delay_max` matured decisions to conclude that a route without verified signals is
ineffective, and in world 1 this costs ~3 more decisions per objective than current CAM spends there. Learning was
expected to remove that cost; at this scale it did not (it did reduce abandoning working deployments held-out:
3 vs 7). The adapt / replace counts mix routes (current CAM stays mostly on self-host, the only route it uses).

## 7. Focused validation with the actual CAM Live architecture (live Ornith-1.5-9B, m73.6 weights, the real runtime)

One GPU (RTX 3090, GPU 3 lent by the CAM Reuse pool), world 0, seed 0, 16 decisions per objective, 16 offered
candidates with Ornith's own proposals (512-token reasoning), the default (live) configuration; all arms from CAM's
lifetime weights m73.6 (weights mode). Learning: 4 train features x 2 passes (8 objectives). Held-out: 4 test features
x 2 passes, weights-only from each lifetime's final checkpoint (105 decisions for MS - the driver fix of section 5.7),
learning / experiments / probes off. Arms: **L** current CAM; **MS** the strategic level with strategic learning
(Ornith generates candidate strategies in deliberation; its rating is the prior); held-out **MS** (strategic network at
full authority) and **MSn** (the same MS weights, strategic network off: the evidence model decides) - the cleanest test
of what the learned strategic network adds. MS0 was not repeated on the GPU (CPU: MS = MS0 within noise). Code
822f3759c (learning L: dd182415b; identical for L). Evidence `docs/evidence/MULTISCALE/gpu/`.

| | achieved | verified return | route switches | platform-best objectives achieved |
|---|---|---|---|---|
| learning, L | 4 / 8 | 0.387 | 2.75 | 1 / 4 |
| learning, MS | **6 / 8** | 0.378 | 0.62 | **4 / 4** (all by self-host) |
| held-out, MS (network at full authority) | 6 / 8 | 0.370 | 0.12 | 4 / 4 |
| held-out, MSn (same weights, network off) | 6 / 8 | **0.444** | 0.12 | 4 / 4 |
| held-out, L | **8 / 8** | **0.531** | 0.88 | 4 / 4 |

* Learning, MS - L: return -0.009 [-0.097, +0.077] (p 0.86; 4 higher, 4 lower); achieved +2 of 8 (p 0.63). Late
  objectives (4-7) vs early (0-3): MS 0.294 -> 0.462, L 0.376 -> 0.397 (n = 4 each).
* Held-out, MS - MSn: -0.074 [-0.242, +0.080] (p 0.45): **the learned strategic network does not improve decisions on
  the real architecture either.**
* Held-out against current CAM's own trained weights: MS - L -0.162 [-0.354, +0.028] (p 0.15; 2 higher, 6 lower),
  MSn - L -0.088 [-0.220, +0.033] (p 0.30); achieved 6 vs 8 of 8. **On unfamiliar objectives with live Ornith the
  strategic level made CAM slightly worse, not better** (n.s.; one world, one seed, 8 objectives).
* What the strategic level did with live Ornith: Ornith's deliberation produced sensible candidate strategies ("build
  the feature by reading each component's documentation and installing in dependency order", "deploy the whole
  stack from the platform orchestrator", "enable the marketplace plugin that advertises the feature"); its own rating
  put the self-host strategy first (prior 0.6 vs 0.5), and the first verified intermediate outcome (a component
  healthy) makes a strategy "working" for the evidence model - so CAM committed to Ornith's self-host strategy in every
  objective, adapted its tactics after failures (35 adapt, 0 switch decisions while learning) and never used the
  platform or a plugin deliberately; the bundle was taken once. The strategic network never earned authority (0.00
  after 102 matured labels); 12 deliberations, 4 restatements filtered (`dup_cos`).

## 8. Verdict

**The evidence does not support integrating the multiscale strategic level into CAM Live now.** The operator's
condition was that targeted evidence show the mechanism improves strategic decisions and objective achievement
*through experience*; it does not:

1. **Strategic learning does not pay off.** The strategic network acquires real knowledge (held-out it is far better
   than the same network untrained: CPU 0.626 vs 0.554 and 0.242 vs 0.125, with 2-6x less time on routes that cannot
   work), but it never earned authority during any of the five lifetimes (0.00 after 61-120 labels), and at full
   authority it is no better than the unlearned evidence model (CPU -0.02 / -0.03, GPU -0.07; all n.s.). No arm's
   later objectives were better than its earlier ones on CPU.
2. **The mechanism itself helps at debug scale but not on the real architecture.** Committing to a strategy and
   abandoning it only on adequate evidence improves verified return over current CAM on CPU in both worlds (learning
   +0.41 and +0.12; held-out +0.17 and +0.22) - mainly because it completes delayed routes that current CAM's
   interleaved exploration restarts; there the base policy is a near-uniform trainable policy with no idea of an
   overall approach. With live Ornith, which brings its own coherent approach, the level committed CAM to Ornith's
   preferred self-host strategy: more objectives while learning (6 vs 4 of 8) at the same return, and held-out
   slightly worse than current CAM (return -0.16 / -0.09 with the network on / off, 6 vs 8 achieved; n.s.).
3. **Costs and limits.** It spends more decisions on routes that cannot work (CPU world 1: +2.8 per objective vs
   current CAM) because the evidence model needs up to `delay_max` matured decisions to conclude a route without
   verified signals is ineffective; any verified intermediate outcome makes a strategy "working" even when far more
   progress is needed. SLS was built so that alternative approaches coincide with tool families; in the live Discord
   deployment good strategies span tool families (research on the web, post on Discord, write email), and a 0.95 focus
   on one strategy's operations would sharply narrow CAM's action mix - the SLS evidence does not establish that this
   transfers.

The code stays on `feat/cam-multiscale`, inert unless `ms.enabled` (default false); no integration configuration is
proposed. What would have to change before another attempt (not done here, to keep within the directive's limits on
testing campaigns): strategic authority from a policy-level, propensity-weighted test of strategy choices rather than
one-step consequence forecasts; an evidence model that measures progress toward the objective (not any intermediate
outcome); strategies that are generated with cross-family operations and validated in an environment where they are
not tool families.

**Findings that matter outside this workstream (fixed here, pre-existing on `feat/cam-live`):**
* `eval/servicelab.py cmd_run` saved every objective's checkpoint to the same immutable path; all saves after the
  first failed silently. **LCL's ServiceLab held-out "trained weights" (docs/LCL.md) were the weights after the first
  of 8 learning objectives** (`learn_L/agent_checkpoint`: `agent decisions=13`). Fix: `save_latest`.
* ServiceLab's verifier answers a component health query when the runtime measures it - after the *next* action - so
  a failed install followed by a successful install of the same component labels the failed one positive. Fixed for
  SLS (`SLSVerifier`, answers per action); family SL unchanged here.

## 9. The live failure mode: a base proposer that re-deliberates and never commits (2026-12-03)

The live session reported (runs 2-10, ~800 decisions; `/workspace/agentrs-cache/research_notes/
live_evidence_run9_commitment.md`): Ornith's reasoning re-derives CAM's strategy every decision and ends "first, let
me gather a bit more info"; proposals and choices are dominated by internal.inspect, web.search, wait and server reads;
outward writes are almost never chosen (p_base 0.116 for account.create_credential vs 0.396 for a read; LCL's learned
utility and support 0 for never-executed writes; LCL's exploration weights external writes down to 0.25). Question:
does holding a committed strategy reduce re-deliberation and increase executed multi-step options?

**Measures** (`scripts/ms_commit.py`, per objective up to its achievement): share of information actions
(servicelab.inspect, internal.*, wait); decisions before the first state-changing action; consecutive state-changing
actions on one route (an executed multi-step option: the longest run, runs of >= 2 and >= 3); route changes between
state-changing actions.

**In the runs above, ServiceLab-Strategic did not reproduce the failure**: the debug agent's information share was
3-12 %, live Ornith's 6-26 %, and every arm started changing the service within ~1 decision. On live Ornith the
strategic level *raised* the information share (learning 0.25 vs 0.20; held-out 0.16 / 0.26 vs 0.06), because Ornith's
own strategy was "read each component's documentation, then install"; it cut route switching between writes (0.62 vs
2.75 learning, 0.12 vs 0.88 held-out) and lengthened the longest same-route run (held-out 8.9 vs 6.6).

**The condition, reproduced** (evaluation-only, default off): `lcl.base_read_bias = 20` multiplies the base
distribution's and the offer ranking's mass on information actions (an information-preferring proposer prior), and
`--external-writes` declares SLS's state-changing tools as external writes, so LCL's exploration weights them down as
it does CAM's live outward actions. Current CAM then spends 42-49 % of its decisions on information actions, as live.
Same protocol as section 6 (CPU, worlds 0 and 1, seeds 1-2, 12 learning objectives, identical initial weights; code
1babbde80). Evidence `docs/evidence/MULTISCALE/procrastination/`.

| world 0 / world 1 | L (current CAM) | MS0 (strategic level, no strategic learning) | MS (with strategic learning) |
|---|---|---|---|
| achieved (of 24) | 4 / 5 | **21 / 12** | 18 / 12 |
| verified return | 0.167 / 0.206 | **0.632 / 0.377** | 0.492 / 0.372 |
| information-action share | 0.42 / 0.49 | **0.13 / 0.16** | 0.12 / 0.22 |
| decisions before the first state-changing action | 0.67 / 1.42 | 0.42 / **0.08** | **0.13** / 0.33 |
| longest same-route run of state-changing actions | 4.1 / 2.7 | 3.3 / **4.1** | **4.3 / 4.3** |
| runs of >= 3 such actions per objective | 0.92 / 0.54 | 0.83 / **1.13** | **1.04** / 1.00 |
| route changes between state-changing actions | 1.46 / 1.88 | **0.71** / 1.79 | 1.00 / **1.33** |
| decisions on routes that cannot work | 0.33 / 1.08 | 1.21 / 5.17 | 1.75 / 5.75 |

Paired: MS0 - L +0.465 [+0.330, +0.594] (w0, p < 0.001, 20 of 24 higher), +0.170 [-0.013, +0.353] (w1, p 0.091;
achieved +0.29, p 0.039); MS - MS0 -0.140 [-0.274, -0.007] (w0, p 0.059), -0.004 (w1).

**Reading.** Under an information-preferring proposer, committing to a strategy cuts the information-gathering share by
about 3x and multiplies objectives achieved (w0 4 -> 21 of 24) - the commitment mechanism addresses the failure mode in
this controlled setting. Strategic learning again adds nothing (slightly worse in world 0). The cost is unchanged: ~4-5
more decisions per objective on routes that cannot work (world 1).

**Why this is still not an integration case.** (1) It is shown at debug scale with a *simulated* prior; on the real
architecture in SLS the strategic level committed to Ornith's own read-first strategy and did not help (section 7).
(2) Commitment helps here because SLS's strategies are tool families whose actions are mostly state-changing. Live,
the structural candidates would be families such as web.* (reads only) or discord.* (mixed), and Ornith's generated
strategies can be read-first; committing to those would entrench the failure, not remove it. (3) The evidence model
needs verified outcomes of a strategy's own actions: live, only Discord actions have verifiable outcomes (a reply within
6 h, a join within 24 h); email / account / publish strategies would never show one and would be abandoned after
`delay_max` matured decisions, then cycled. The next step this evidence supports is a validation with live Ornith under
the procrastination condition (or a Discord-like staging environment with outward actions and delayed verified
replies), not a live integration. The settings tested here: `ms.enabled=true` (`ms.learn=false` for MS0), defaults
otherwise.
