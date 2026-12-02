# MULTISCALE — strategic, tactical and operational decisions in one learner (directive 2026-12-01)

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

## 6. Results

(pending)
