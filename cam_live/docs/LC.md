# LC — the complete learning cycle (amendment 2026-11-29d, Directive 1 §4-§7, §9; Directive 2 §1, §3, §5)

Owner: workstream LC. Code: `src/cam_live/predict/lc.py` (section `lc`, off by default), `scripts/lc_env.py`
(ServiceLab), `scripts/lc_items.py`, `scripts/lc_embed.py` (the one GPU job), `scripts/lc_cycle.py` (harness),
`scripts/lc_report.py`, `scripts/lc_probe.py`, `scripts/lc_batch.sh`; config `configs/lc_cycle.yaml` (extends
`ornith_live6.yaml`); tests `tests/predict/test_lc.py`. Outputs: `/workspace/camlive/runs/cam_live/lc/`.

**Status (2026-11-29 ~22:30 UTC; numbers in §6-§8).** On the full-size Ornith CAM (Ornith-1.5-9B embeddings,
52.7 M experiential network) in ServiceLab, 8 worlds x 8 objectives x 20 decisions, paired by world:
* **v1** (n-step goal-conditioned value + hindsight + CandidateAttention + authority gate): understanding improves
  (outcome log-loss 2.12 -> 0.39; the value's ranking against the oracle 0.45 -> 0.72, +0.109 [0.014, 0.203] over the
  no-update twin and +0.149 [0.089, 0.202] over counting in objectives 4-7) and transfers through the weights alone to
  unfamiliar objectives (ranking 0.73 vs 0.52, +0.211 [0.064, 0.328]); but the gate never gave authority (beta 0 in
  1279 decisions: 10 decisions produced objective progress, too little realised-return evidence), so the learned
  value changed only the experiments (chosen-action progress there +0.106 [0.029, 0.196]); objectives 1 vs 0 of 64.
* **v2** (+ a goal-free head "this action yields a verified outcome" steering 30 % experiments, prioritised replay,
  flatter history-free prior): **better verified outcomes caused by neural learning** - return +0.070
  [0.027, 0.111] (p 0.031) over the identical network without updates, +0.123 [0.052, 0.192] in objectives 4-7,
  +0.035 [0.003, 0.072] over counting; 5 vs 1 vs 2 of 64 objectives; growing with experience. **Caveat: carried by
  the experiments** (+0.160 there, +0.010 n.s. outside them); authority stayed small (beta 0.09) and the goal value
  itself did not learn to rank in v2 (0.49; not mainly the prioritised replay: 0.545 without it; the one-step value
  ranks 0.63).
* **v3** (v2 + hindsight-evidence authority): no more authority than v2 (partial correlation of the value's
  predicted advantage with realised hindsight-goal returns ~0.0-0.08 over ~1000 rows per lifetime): the value does
  not rank the intermediate verifiable goals either - an informative negative.
* **Transfer (weights only; memory, replay, optimizer, target, gate, calibration reset):** v2's weights on
  unfamiliar objectives of the same mechanics: return +0.112 [0.061, 0.170] (p 0.008), 4 vs 0 of 32 achieved, vs a
  fresh agent with the same backbone, tools, context and budget - again through the experiments. In a world with
  other hidden mechanics: no gain and slightly worse choices (ranking -0.078 [-0.136, -0.021]).
* **Where it lives:** trained network + fresh heads +0.057, fresh network + trained heads +0.047, both +0.108 over
  fresh (4 worlds): distributed. Ablations: a heads-only learner on the frozen core gets ~85 % of the in-lifetime
  gain; the one-step value behaves the same as the n-step one and ranks better (0.63 vs 0.50).

## 1. The question and the smallest intervention

Attempt 5's counterfactual: unshrunk learned values would have changed 0 of 58 choices (Q spread 0.003 vs prior gap
0.43). EU: beliefs collapse in training and the consequence readout bypasses z. LA: Q is one-step. The three gaps are
treated as hypotheses; LC adds three loss terms on the *same* central latent z_t(a) = DecisionTrunk(E(h_t), e(a), e(g))
of the existing experiential core, and two small heads (nothing bypasses z):

* **(a) long-horizon goal-conditioned value** `GoalValueHead`: Q(z_t(a), g) ~ E[sum gamma^k r_{t+k}], trained by
  sequence replay over the actual trajectories with n-step targets (n = 4, gamma 0.9) bootstrapped from an EMA target
  copy of the whole network (core, trunk, encoders, heads; tau 0.02 per step). Imagined rollouts never become labels.
* **(b) hindsight relabelling to verified outcomes** (`her_goal`): half of the replayed decisions are relabelled to
  an outcome the environment verified later in the same trajectory, phrased in the objective's own template
  ("Achieve the verified outcome: <outcome>"), reward 1 at the verifying decision. Information actions are never
  achievement. How the world works is learned goal-free by `OutcomeHead` (result class of every executed action) and
  by (c).
* **(c) action-conditioned multi-horizon latent transition with anti-collapse**: the existing
  `predict.world.LatentTransition(z_t(a), dt = k x 60 s, b_t)` predicts the EMA target's belief k = 1 / 4 / 16
  decisions later (cosine, stop-gradient target), VICReg variance / covariance on the online beliefs.

Selection (rule `lc_value`, harness only): pi ~ pi0 exp(beta_t (Q - max Q) / sigma_t), executed with a 5 % floor;
pi0 = Ornith's prior over the candidates; sigma_t a historical scale of realised returns (never the candidate set's
spread). **Authority** beta_t = 20 x level of `AuthorityGate`: the one-sided 95 % lower bound (Fisher z) of the
partial correlation between the predicted advantage Q(a_t) - V_t and the realised return G_t given the predicted
state value V_t, over matured executed decisions, scaled to 1 at 0.5. A value whose preferences between actions do
not predict realised returns gets none, however large. Experiments (10 % of decisions, LA's experimental policy):
(pi_X + pi0) / 2 with pi_X from one ensemble member's *untrusted* value; never enters the gate.

## 2. Environment: ServiceLab (`scripts/lc_env.py`)

Why not the workshop: its consequences are immediate (units per run) and it has no preparation actions; the operator
asked not to optimise it. Why not SW / MECH / research directly: their actions are code or free text that Ornith must
generate per decision - a GPU hold per decision on a GPU shared with live attempt 6, XA and LA (one LC hold in
~6.5 h was all that was available). The Crucible open-world branches are a separate framework (`crucible/src/crucible`
with its own services, social, commerce and runtime packages; 1654 files on `feat/crucible-5-openworld`): a major new
dependency, not used.

ServiceLab: getting features of a software service working. Eight components (database, cache, message queue, auth
service, tls certificate, search index, web server, object storage), three implementation variants each, of which one
is compatible in a world; a hidden prerequisite DAG; each feature (user login, full-text search, ...) requires its
named component plus one drawn per world. `install(component, variant)` succeeds iff the prerequisites are installed
and the variant is the compatible one (the failure says "dependency error" or "incompatible", never which);
`inspect(component)` returns the prerequisites (information only, never achievement). After every action the
environment's checks verify newly healthy components and the objective's acceptance check reports k of 2 tests
passing (Trust.VERIFIER items). The objective's reward is the verified change of that share; prerequisites have no
test of their own, so preparing them earns nothing immediately (the delayed credit LA's one-step Q cannot give).
Closure of a feature: 4.1 components on average (2-8); a uniformly random policy achieves 2.5 % of objectives in
20 decisions. Mechanics are fixed per world and shared by its objectives; each objective starts from an empty
installation and an empty context window. Train features: user login, full-text search, file uploads, background
jobs; held-out (unfamiliar) features: page caching, https access, public website, order history.

Ornith's part: every text CAM sees (463: actions, results, verified outcomes, goals, documentation for worlds 0-31)
embedded once by Ornith-1.5-9B through CAM's qwen3_5 path (`lc_embed.py`, one GPU-lock hold), and Ornith's prior over
the complete action set for each objective (`predict.candidates.action_prior_scores`, native call syntax, native
prompt with the objective and the tools; history-free: the OWN RECORDS are empty, so pi0 does not react to results -
a limitation of running without a GPU per decision). Everything else - the 52.7 M experiential network of
`configs/lc_cycle.yaml`, heads, learning - is the real module code on CPU. The proposer is replaced by the complete
action set (32 candidates, the schema walker's offer); LoRA / bridge are at zero and not trained.

## 3. Arms and protocol (`scripts/lc_cycle.py`, `scripts/lc_jobs.sh`)

A *lifetime* is 8 objectives in one world (the 4 train features twice), 20 decisions each, an objective ending at
achievement. Arms share the seeded initial weights, the action-sampling stream and the training stream, so decision 0
of every arm is identical.

| arm | what differs |
|---|---|
| L | the full mechanism (n-step TD value, hindsight goals, transition + VICReg, core and heads trained, 3 steps per decision) |
| NL | identical, gradient updates disabled (same gate, experiments, pi0) |
| R | non-neural competitor: tabular Monte-Carlo value of each action over the lifetime ("counting"), same gate |
| L1 | one-step value (n = 1, no bootstrap: LA's Q) |
| LnoH | no hindsight relabelling |
| LnoT | no transition objective / anti-collapse |
| Lh | heads only (the experiential network stays at its seeded initialisation) |

Transfer (weights only) and where the knowledge lives: from each world's final L weights, the 4 held-out features of
the same world. Reset: replay (written memory / experience), optimizer, target network (= the loaded weights), the
authority gate and the return scale (task calibration), every context window. E = trained experiential network +
trained heads, Ec = trained network + fresh heads, Eh = fresh network + trained heads, Ef = fresh (the same backbone,
tools, context and budget), all with in-run learning; Enl = trained weights without learning; NLf = fresh without
learning. Heads-only in-run learning (Hb / Hc / Hh / Hf, the same four weight combinations) isolates the network's
representation from what in-run core learning would add. Other world (p4): E's weights in a world with other hidden
mechanics (Ex) vs fresh (Efx).

Measures (evaluation only, never given to the learner): achievement; discounted return of the verified rewards;
decisions to achievement; the mass of the executed distribution on the oracle's progress actions (`mass_good`;
under pi0: `mass0_good`); chosen-action quality; AUC of Q over the 32 candidates against the oracle's labels
(action-value accuracy); prequential log-loss of the outcome head on the executed action (understanding); authority
(beta, gate); argmax changes against pi0 (influence). Paired contrasts: per world the mean over objectives, then the
mean over worlds with a cluster-bootstrap 95 % interval and an exact sign-flip p (`scripts/lc_report.py`).
Representation (`scripts/lc_probe.py`): held-out-by-world linear probes of b for "component c installed earlier in
this objective" and EU's belief-spread measure.

## 4. What development found (before the main runs)

* **Ornith's history-free prior is degenerate as a policy.** For every objective it puts 0.98 on `inspect` (head
  log-probability of `install` -11 nats: "inspect first" is a sensible first step, but without OWN RECORDS the prior
  cannot know it already inspected). pi0 alone, untempered: 0 of 64 objectives, 0 verified progress in 320 decisions
  (`runs/cam_live/lc/dev/p_v2_untempered`). All arms therefore use pi0 = softmax(prior / 5) (P(install) 0.24); this
  is the backbone component of every arm and is not learned. It reproduces LA's finding that Ornith's prior is
  peaked on an information-only action, in a form CAM has to overcome.
* **The first authority gate passed spuriously.** A raw correlation of the predicted advantage with G - V shares the
  model's own -V term (it passed at 0.95 on an untrained network that never achieved anything). Then a partial
  correlation still opened for an untrained network (0.29) because decisions inside an objective are dependent (one
  achievement raises the return of every earlier decision; a repeated action repeats its prediction). The gate now
  uses the partial correlation with a leave-one-objective-out jackknife and >= 3 objectives (tests: two nulls).
* **Exploration is the bottleneck of the cycle, not the value.** With experiments from the untrusted value alone,
  the tempered pi0 found almost no verified progress (4 successful installs in 160 decisions, most attempts failing on
  missing prerequisites), so no learning signal reaches the objective's value. Experiments now add the transition
  ensemble's disagreement (IMP's randomised prior functions: members disagree about actions never tried; training
  makes them agree where there are data) - information gain used for exploration only, never as achievement.
* **Q learns to rank, the gate refuses it correctly when it is wrong.** On a debugging cache (random embeddings)
  the value's AUC against the oracle reached 0.85-0.93 by the third objective, but it kept preferring a component
  it had already installed (history-insensitive): experiments executed those no-ops and the gate's statistic went
  negative. This is EU's "z loses the history" in action. `CandidateAttention` (each candidate attends to the core's
  own token states, writing into z) is the minimal change; it is on in the main runs and ablated (LnoA).
* **Informative errors.** Uninformative "dependency error" messages made the world unlearnable in 160 decisions for
  any arm; real package managers name the missing dependency, so ServiceLab's errors now do (an oracle-free scripted
  reference that follows them achieves 98 % in 10.6 decisions; a uniformly random policy 2 %; a policy that knows
  the world's mechanics needs ~4).
* **Compute.** The machine's CPU is an AMD EPYC 7402 (24 physical cores, no AVX-512 / bf16). One training step of
  the 52.7 M network (16 windows, online forward + backward, two target-network forwards, AdamW) took 6-15 s per
  process under the shared load, so a 160-decision lifetime took ~2 h on CPU: the protocol could not finish by the
  rental's end. After the session restart (20:55) the experiments run on the GPU under the machine's lock in holds of
  at most 720 s (`scripts/lc_gpu_batch.py`): at the hold's end every job saves its complete state (weights, target,
  optimizer, replay, gate, random states) at its next objective boundary and resumes in the next hold; the GPU is
  free between holds. Matched budgets: every arm of a comparison runs the same objectives, decisions and steps per
  decision on the same device.

## 5. Relation to XA's diagnosis (received 21:25)

XA (docs/XA.md): on Ornith the representation does not collapse and history partly reaches z; what fails is the
prediction of the *goal-relevant* consequence of each candidate (within-decision spread of predicted units 0.016
against 1.5 for counting; ranking 0.47-0.55 for every weight set; counting over the same experience 0.74), and no
pathway estimates value in context for new mechanics. LC's value head is that goal-consequence predictor with the
future added: its n-step target is the verified goal-relevant reward of the action itself (the objective's pass-share
change) plus the bootstrapped value of what it enables, read per candidate from z_t(a), into which each candidate
reads the core's own token states (CandidateAttention: "what happened when I did something like this", inside the
central representation, where EU's readout bypassed it). Hindsight goals give it targets when the objective's own
reward does not vary (the live case). XA's honest baseline - counting over the run's own history - is arm R
(tabular Monte-Carlo value per action, same gate). XA's point (a) - the anti-collapse objective is not the
bottleneck on Ornith - is tested by the LnoT ablation rather than assumed.

## 6. Results, v1 (`runs/cam_live/lc/main_gpu/p1`, code 5e0b58ce, configs/lc_cycle.yaml; 8 worlds x 8 objectives x 20 decisions, paired by world)

Over the lifetime (objectives 0-7), and in the second half (objectives 4-7), per-world means, cluster bootstrap 95 %
over worlds, exact sign-flip p (`report.md`, `report_from4.md`):

| measure | L | NL (no updates) | R (counting) | L - NL (obj 4-7) | L - R (obj 4-7) |
|---|---:|---:|---:|---|---|
| objectives achieved | 1 / 64 | 0 / 64 | 0 / 64 | +0.031 [0.000, 0.094] | +0.031 [0.000, 0.094] |
| value ranking vs oracle (AUC over 32 candidates), obj 4-7 | 0.665 | 0.556 | 0.516 | **+0.109 [0.014, 0.203]**, p 0.086 | **+0.149 [0.089, 0.202]**, p 0.016 |
| outcome-head log-loss on the executed action, obj 4-7 | 0.385 | 2.120 | 2.119 | **-1.735 [-1.916, -1.553]**, p 0.008 | -1.734 |
| quality of the chosen action in experiments (oracle progress), obj 4-7 | 0.143 | 0.037 | 0.068 | **+0.106 [0.029, 0.196]**, p 0.125 | +0.075 [-0.034, 0.188] |
| quality of the chosen action outside experiments | 0.018 | 0.016 | 0.010 | +0.002 [0.000, 0.007] | +0.008 [0.002, 0.016] |
| authority beta | 0 throughout | 0 | 0 | | |

Learning curve of L's value ranking by pairs of objectives: 0.45, 0.49, 0.61, 0.72 (NL 0.55, 0.53, 0.54, 0.58; R
0.49-0.52). What the cycle shows in v1: steps 1-6 happen - CAM meets unknown mechanics, predicts each candidate's
consequence and value, chooses, observes, updates its weights, and its understanding measurably improves (the
outcome head from every experience; the goal value's ranking from chance to 0.72). Step 7 happens only where the
untrusted value is allowed to act (experiments: the chosen action makes progress 3.9 x as often as NL's). Outside
experiments it never acts: **the authority gate never opened** (beta = 0 in all 1279 decisions), because its
evidence is the realised objective return of executed decisions, and only 10 of 1279 decisions produced any
objective progress - with no authority the executed policy is pi0, which produces no returns, so no evidence
accrues (an evidence-starvation loop, not a value or representation failure). Step 8 (better verified outcomes) is
not established: 1 vs 0 of 64 objectives.

Representation (`lc_probe.py`, held out by world, `probe_p1.json`): "component c was installed earlier in this
objective" is decodable from the untrained core's belief b at AUC 0.85 and from L's trained b at 0.52 (chance);
belief spread 0.80 -> 0.55. Training moves the history out of b (EU's finding, here on Ornith embeddings); the value
still ranks at 0.72 because each candidate reads the core's token states through CandidateAttention, so the
history is used through h, not through b. The VICReg / transition terms did not keep it in b.

### v1, weights-only transfer to unfamiliar objectives, same mechanics (`main_gpu/p3`, CPU)

Source: each world's final v1 L weights; test: the 4 held-out features of the same world (4 objectives x 20
decisions); replay, optimizer, target, authority gate and return scale reset. Frozen transferred weights (Enl) vs
fresh frozen (NLf), 8 worlds: value ranking 0.727 vs 0.517 (**+0.211 [0.064, 0.328], p 0.023**), outcome log-loss
0.50 vs 2.12 (p 0.008), discounted return 0.106 vs 0.067 (+0.039 [0.005, 0.090]), authority 0.15 vs 0.00 (the gate
opened in some worlds on objectives the weights never saw); no objective achieved by either. With in-run learning
(E vs Ef, 8 worlds, `report_p3.md`): ranking 0.608 vs 0.454 (+0.153 [0.028, 0.277], p 0.070), outcome log-loss 0.35
vs 0.65 (-0.30 [-0.50, -0.04]), return +0.004 [-0.042, 0.055], 2 vs 2 of 32 achieved, authority 0 in both. In-run
updates on the new objectives *lower* the transferred ranking (E 0.608 vs frozen Enl 0.727, -0.119 [-0.240, 0.013])
and the gate never opens for E (0.15 for Enl): new-objective updates interfere with what was transferred. What transfers through
the weights alone is the mechanism knowledge (which installs work, what follows what) as value ranking and outcome
prediction; it is not yet enough to achieve the unfamiliar objectives in 20 decisions under pi0 with a starving gate.

## 7. Results, v2 (`runs/cam_live/lc/v2/p1`, code 5b3470cf, configs/lc_cycle2.yaml; GPU, 3 slots)

v2 keeps everything of v1 and adds what v1 showed missing at the start of the cycle (exploration that produces
verified outcomes): a goal-free head on z predicting "this action yields an independently verified outcome",
trained on every executed action, that steers the experiments (30 %) together with the untrusted value and the
transition ensemble's disagreement; its counting competitor in R (per-action Beta posterior of a verified outcome);
prioritised replay; Ornith's history-free prior / 20.

| measure (8 worlds x 8 objectives) | L | NL | R (counting) | L - NL | L - R |
|---|---:|---:|---:|---|---|
| objectives achieved | 5 / 64 | 1 / 64 | 2 / 64 | +0.062 [0.016, 0.125] | +0.047 [0.000, 0.109] |
| discounted verified return | 0.125 | 0.055 | 0.089 | **+0.070 [0.027, 0.111], p 0.031** | +0.035 [0.003, 0.072] |
| same, objectives 4-7 | 0.180 | 0.057 | 0.117 | **+0.123 [0.052, 0.192], p 0.023** | +0.063 [0.007, 0.122] |
| chosen action makes progress (oracle) | 0.088 | 0.038 | 0.053 | **+0.050 [0.026, 0.078], p 0.008** | +0.035 [0.013, 0.060] |
| ... in experiments | 0.204 | 0.044 | 0.112 | +0.160 [0.090, 0.228] | +0.091 [0.023, 0.165] |
| ... outside experiments | 0.046 | 0.036 | 0.031 | +0.010 [-0.008, 0.028] | +0.014 [0.001, 0.029] |
| goal value's ranking (AUC vs oracle) | 0.495 | 0.536 | 0.494 | -0.040 [-0.099, 0.029] | +0.002 |
| outcome log-loss | 1.116 | 2.080 | 2.068 | -0.964 [-1.067, -0.866] | -0.952 |
| authority beta (mean) | 0.086 | 0.078 | 0.014 | | |

Learning curve of L (by objective): return 0.03, 0.10, 0.02, 0.13, 0.15, 0.15, 0.16, 0.26; chosen-action progress
0.03 -> 0.16; NL flat. **The cycle closes in v2, through goal-free consequence knowledge:** CAM learns from every
action which actions yield verified outcomes (in the core and a head on z), uses that to choose its experiments,
those produce more verified outcomes and objective progress than the identical network without updates and than
counting the same consequence per action, and the gain grows with experience. What it does **not** show: the goal
value did not learn to rank in v2 (0.49; v1 reached 0.72 without the verified head and prioritised replay), and the
authority gate gave the main policy little influence (beta 0.09), so the gain is carried by the 30 % experiments.

## 9. Next steps (for the new instance)

1. **Into the agent (XA's (1) + (2)).** `predict.lc`'s value head is XA's lifetime z-head with in-run refresh and
   same-mechanism retention; register it as a learner provider (frequent timescale, EU's refresh + retention
   restricted to the current run / family) and give LA's Q its prediction as the declared family's x_f(a). Replace
   the LC gate by an LA authority signal that sees ranking evidence: the calibration map's slope with LA's
   propensities and betting (W+-) tests (anytime-valid, off-policy aware) - LC's gate is prequential and
   jackknifed but neither. Then the workshop arms B / LA / LA+(1) / LA+(1)+(2), updates on vs off, several seeds.
2. **Authority before final-goal success.** v1 / v2 show the binding limit is evidence: knowledge acts only in
   experiments. v3 (hindsight-evidence gate) tests whether verifiable intermediate outcomes can supply it; whatever
   its result, the live run needs the same thing (membership never varies).
3. **History in b.** Training moved the history out of the belief (probe 0.85 -> 0.52); the value used it through
   the core's token states (CandidateAttention). The goal-free verified-outcome head steered experiments into
   repeats of already-installed components (no-ops 2-8 per objective in v2): its history sensitivity is the next
   thing to fix (it reads z, which does carry CandidateAttention; it needs the same per-candidate read of history).
4. **Learned intentions (D1 §7).** The substrate exists: a goal-conditioned value over verified-outcome goals from
   CAM's own repertoire. An intention u = a goal from that repertoire chosen by pi(u | z, g) ~ exp V(z, g | u
   achieved) (trained on hindsight), given to Ornith as a digest line ("CAM intends: achieve <outcome>") or through
   the latent bridge, and graded by the realised outcome. Not built.
5. **ServiceLab with Ornith per decision.** The history-free prior is the main artefact of this harness (P(install)
   1.6e-5 untempered); with a GPU per decision the real proposer / prior with OWN RECORDS replaces it.

## 8. v3: hindsight-evidence authority (coordinator's proposal; `runs/cam_live/lc/v3`, configs/lc_cycle3.yaml)

Identical to v2 except the gate's evidence: at every decision the same goal-conditioned value's prequential
predictions for the chosen action and the state, for each pre-declared verifiable outcome template not yet
verified in the objective (the 8 "component healthy: X"; other features' checks are not run by the environment, so
they are not in the set), are logged before the outcome; when they mature (8 decisions or the objective's end) the
predicted advantage vs the verifier-established truncated return enters the gate for achieved and unachieved goals
alike (~1000 rows per lifetime instead of ~160). Not propensity-weighted (limitation).

Result (8 worlds, paired, `runs/cam_live/lc/cmp/report_from0.md`): v3 - v2: authority beta +0.001 [-0.126, 0.153],
chosen-action progress outside experiments +0.001 [-0.004, 0.007], return -0.003 [-0.009, 0.000], achieved 5 vs 5 of
64; the gate's partial correlation over ~1000 rows per lifetime stayed at -0.09 ... +0.08 (v2's objective-only
statistic: -0.04 ... +0.34). v3 - its own no-update twin: return +0.067 [0.025, 0.108] (p 0.031), chosen-action
progress +0.049 [0.025, 0.077], achieved 5 vs 1 of 64 (v2's result replicated with the other gate). **Reading:** the
extra, unbiased evidence gives no authority because the goal-conditioned value does not predict which chosen actions
lead to verified intermediate outcomes either - the value's goal conditioning is the weak part in v2 / v3 (its
objective ranking 0.49-0.51), not the amount of evidence. With v1's value (ranking 0.72, no prioritised replay) the
same test could come out differently; v2's LnoP ablation is the first step.

### v2, weights-only transfer and where the knowledge lives (`v2/p3`, `v2/p4`, `v2/report_transfer.md`)

Source: each world's final v2 L weights. Reset: replay, optimizer, target, authority gate, return scale, every
window. Test: the 4 held-out features (4 objectives x 20 decisions), in-run learning on, matched budgets.

| contrast | worlds | return | achieved | chosen progress in experiments | outside experiments | value ranking |
|---|---:|---|---|---|---|---|
| E (trained) - Ef (fresh), same mechanics | 8 | **+0.112 [0.061, 0.170], p 0.008** | 4 vs 0 of 32 | +0.178 [0.071, 0.289] | -0.001 [-0.027, 0.029] | +0.016 |
| Ec (trained network, fresh heads) - Ef | 4 | +0.057 [0.010, 0.115] | 0 vs 0 | +0.043 | -0.010 | +0.021 |
| Eh (fresh network, trained heads) - Ef | 4 | +0.047 [0.006, 0.101] | 0 vs 0 | +0.011 | -0.016 | +0.029 |
| Ex (trained) - Efx (fresh), **other mechanics** | 4 | +0.006 [-0.045, 0.066] | 0 vs 1 of 16 | -0.083 [-0.171, 0.004] | -0.028 [-0.048, -0.009] | **-0.078 [-0.136, -0.021]** |

Reading: what CAM acquired transfers through its weights alone to objectives it never pursued **in the same
mechanics** (return almost doubled, 3 vs 0 objectives achieved), again through the experiments; neither the
experiential network alone nor the heads alone carries all of it (each about half of E's gain over Ef, four worlds),
so the knowledge is distributed over the core and the heads that read it. In a world with **other hidden mechanics**
the same weights do not help and slightly hurt the choices (ranking -0.078, chosen progress outside experiments
-0.028): what was learned is mechanism knowledge, not a general strategy - as XA predicted from the workshop (0.40).

### v2 ablations: which part of the mechanism carries the gain (`cmp/report_ablations.md`, 8 worlds each)

| arm (v2 otherwise) | return | - L | - NL | goal value's ranking | outcome log-loss |
|---|---:|---|---|---:|---:|
| L (n-step TD, core + heads trained) | 0.125 | | +0.070 [0.027, 0.111] | 0.495 | 1.12 |
| L1: one-step value (no bootstrap; LA's Q) | 0.124 | +0.000 [-0.024, 0.022] | +0.070 [0.024, 0.112] | **0.634** (L - L1: -0.139 [-0.228, -0.057], p 0.016) | 1.26 |
| Lh: heads only (experiential network frozen at its seeded initialisation) | 0.114 | +0.010 [-0.014, 0.038] | +0.059 [0.008, 0.116] | 0.584 | 0.99 |
| LnoP: no prioritised replay | 0.131 | -0.007 [-0.033, 0.019] | +0.077 [0.031, 0.126], p 0.023 | 0.545 (L - LnoP: -0.049 [-0.107, 0.005]) | 1.08 |
| NL: no updates | 0.055 | | | 0.536 | 2.08 |

Reading, honestly: **neither the long-horizon value nor in-lifetime core training is needed for the v2 gain.** The
one-step value behaves the same and ranks better (bootstrapping from the EMA target on ~500 steps of sparse,
prioritised data adds noise here); a heads-only learner on the frozen Ornith-embedded core gets about 85 % of the
gain (core training adds +0.010 [0.002, 0.023] in chosen-action progress). What carries the gain is the goal-free
consequence prediction (which actions yield a verified outcome) acting through the experiments. Delayed credit (a)
is not what limits ServiceLab within 8 objectives; the anti-collapse / transition term (c) did not keep the history
in b (probe 0.85 -> 0.52 / 0.67); hindsight (b) supplies the goal value's targets, but the value's goal conditioning
stays weak (v3); prioritised replay is not the main reason for that (LnoP ranks 0.545). The transfer swap still shows knowledge in the trained network: Ec (trained network, fresh heads)
+0.057 [0.010, 0.115] over fresh (4 worlds).

## 10. Reproduce, resume, paths

* Inputs: `runs/cam_live/lc/emb2/emb_cache.pt` + `prior.json` (made by `scripts/lc_embed.py` in one GPU-lock hold;
  `--base` / `--prior-from` merge an earlier cache). Everything else is CPU / small-GPU work from a frozen
  `git archive` of an LC commit (`runs/cam_live/lc/code_<sha>/`, the one each run used is in its summary.json).
* One lifetime: `PYTHONPATH=<code>/src python <code>/scripts/lc_cycle.py run --arm L --world 0 --objectives train2
  --config <code>/configs/lc_cycle2.yaml --out DIR [--device cuda] [--init W --init-groups exp,heads]`.
  Many: `scripts/lc_gpu_batch.py CODE JOBS... --slots 3 --hold-s 720 --yield-s 60` (GPU, under the lock; jobs stop
  at an objective boundary with their complete state in DIR/state.pt and resume in the next hold) or
  `scripts/lc_batch.sh CODE JOBS P THREADS` (CPU). Both skip finished runs, so re-running a job list resumes it.
* Reports: `scripts/lc_report.py ROOT --pairs X:Y,...` (per-world means, cluster bootstrap, sign-flip p),
  `scripts/lc_probe.py ROOT ARM...` (belief probes). `runs/cam_live/lc/report_cmp.sh` builds the v1-v4 comparison
  from the symlinks in `runs/cam_live/lc/cmp/`.
* Runs: `main_gpu/` (v1: p1 lifetimes on GPU, p3 transfer on CPU), `v2/` (p1, p2 ablations, p3 transfer / swap, p4
  other mechanics), `v3/`, `v4/`; `dev/` and `main/` are superseded development / interrupted runs (records only).
  Weights to keep (priority order): `runs/cam_live/lc/KEEP.txt`.
* Tests: `tests/predict/test_lc.py` (TD targets against the definition, terminal / truncation, hindsight goals only
  from verified future outcomes, realised returns, the authority gate under two nulls and with signal, selection,
  anti-collapse terms, EMA target, candidate attention, and that ServiceLab's hidden mechanics reach the learner only
  through what was observed).
