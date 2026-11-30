# LC — the complete learning cycle (amendment 2026-11-29d, Directive 1 §4-§7, §9; Directive 2 §1, §3, §5)

Owner: workstream LC. Code: `src/cam_live/predict/lc.py` (section `lc`, off by default), `scripts/lc_env.py`
(ServiceLab), `scripts/lc_items.py`, `scripts/lc_embed.py` (the one GPU job), `scripts/lc_cycle.py` (harness),
`scripts/lc_report.py`, `scripts/lc_probe.py`, `scripts/lc_batch.sh`; config `configs/lc_cycle.yaml` (extends
`ornith_live6.yaml`); tests `tests/predict/test_lc.py`. Outputs: `/workspace/camlive/runs/cam_live/lc/`.

**Status (2026-11-30 01:30 UTC, final for this instance; numbers in §6-§8, §11-§13).** On the full-size Ornith CAM (Ornith-1.5-9B embeddings,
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
  not rank the intermediate verifiable goals either - an informative negative. v4 (without prioritised replay) and
  v5 (with the one-step value, ranking 0.64) give the same: beta 0.05 / 0.003, no exploit-choice gain. **No gated
  goal-value result**: the learned goal value has not yet earned authority in exploit choices in any arm.
* **v6** (XA's in-run goal-family head on z + an anytime-valid, propensity-weighted betting authority): the head
  ranks at chance (0.505) because the goal reward is sparse here (1-6 rewarded decisions per lifetime); the betting
  wealth never grows (log W <= 0.04 of 3.0), beta 0.01, behaviour equals v2's. Clean negative (§11).
* **v2, extended to 16 objectives** (§12): return +0.115 [0.078, 0.140] over the no-update twin (14 vs 2 of 128
  objectives), +0.077 [0.039, 0.114] over counting; **authority starts to be earned** (beta 0.34 in objectives 8-15,
  0.66 at 15) and exploit choices beat counting (+0.017 [0.007, 0.028], p 0.016), though not yet the no-update twin
  (+0.011 [-0.001, 0.023]).
* **v2, extended to 24 objectives** (§13): the verified-outcome gain keeps growing (+0.071, +0.150, +0.187 per
  8-objective block; 26 vs 5 of 192 objectives) and beta keeps rising (0.08, 0.17, 0.45), but the outside-experiment
  gain over the no-update twin does not become significant (+0.009, +0.001, -0.004): the gate's evidence (mostly from
  experiment-chosen actions) does not represent the exploit distribution - step 7 outside experiments is not
  established; the off-policy-valid authority for an informative head is the next step.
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
state value V_t, over matured executed decisions (truncated 8-decision returns), with a leave-one-objective-out
jackknife standard error, >= 3 objectives, the newest 4 objectives only, scaled to 1 at 0.5. A value whose preferences
between actions do not predict realised returns gets none, however large. Experiments (20 % of decisions in v1, 30 %
in v2-v5; LA's experimental policy): pi_X from one ensemble member's *untrusted* value, the transition ensemble's
disagreement (information gain) and, from v2, the verified-outcome head; their realised returns feed the gate like any
executed decision, their scores never do.

## 2. Environment: ServiceLab (`scripts/lc_env.py`)

Why not the workshop: its consequences are immediate (units per run) and it has no preparation actions; the operator
asked not to optimise it. Why not SW / MECH / research directly: their actions are code or free text that Ornith must
generate per decision - a GPU hold per decision on a GPU shared with the live run, XA and LA (LC's holds waited
5-25 min each). The Crucible open-world branches are a separate framework (`crucible/src/crucible`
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

**v4** (v3's gate without prioritised replay, `runs/cam_live/lc/v4`, configs/lc_cycle4.yaml, 8 worlds): value ranking
0.535; authority 0.050 (beta > 0 only in objectives 3-5); v4 - its no-update twin: return +0.077 [0.030, 0.126]
(p 0.023), exploit-choice progress +0.009 [-0.005, 0.024]; v4 - LnoP (the same without the hindsight gate):
return +0.000 [-0.005, 0.006], exploit +0.001 [0.000, 0.003], beta -0.017. Same reading as v3: the gate's evidence
is not what is missing - a value whose goal conditioning ranks ~0.5 earns nothing from more evidence.

**v5** (v3's hindsight-evidence gate with the one-step value L1, the best-ranking value; coordinator's arm,
`runs/cam_live/lc/v5`, 8 worlds): the value ranks 0.643 (+0.107 [0.022, 0.194] over the no-update twin), but the
authority it earns is *lower* than with the objective-only gate: beta 0.003 vs 0.136 (L1 in v2; -0.133 [-0.331,
0.000]); exploit-choice progress -0.005 [-0.011, 0.001] vs v2's L1; return +0.064 [0.012, 0.115] over its twin, all
from experiments. **No gated goal-value result yet.** A value that ranks the objective's candidates at 0.64 does not
predict which of its chosen actions lead to verified intermediate outcomes (the hindsight rows dilute the
objective's own, weakly positive evidence). The next-instance step is XA's in-run refreshed z-head for the goal family
feeding an evidence-aware gate (§9 item 1).

## 9. Next steps for the new instance (priority order)

1. **A goal-family value that ranks, feeding an evidence-aware gate (the missing step 7 in exploit choices).**
   v1-v3 show where the cycle breaks: knowledge acts only in experiments because the gate gets no usable evidence.
   On ServiceLab first (cheap, CPU / GPU-light, paired worlds), build XA's in-run refreshed z-head for the goal
   family (a GLM on standardised z refit each decision on this objective's executed outcomes, retention restricted to
   the current mechanism; XA: 0.74 prequential) and feed it - and LC's one-step value (0.63) - to the hindsight-
   evidence gate (v3 / v5). Success: beta > 0 and exploit-choice progress above v2 without hurting return.
2. **The same in LA's agent (XA's (1) + (2)).** Register the head as a learner provider (frequent timescale, EU's
   refresh + same-family retention) and give its prediction to LA's Q as the declared family's x_f(a); give LA an
   authority signal that sees ranking evidence (calibration-map slope with LA's propensities and betting tests:
   anytime-valid, off-policy aware - LC's gate is prequential and jackknifed but neither); raise the alpha cap only
   with that reliability. Arms on the workshop: B / LA / LA+(1) / LA+(1)+(2), updates on vs off, several seeds.
3. **Keep the goal-free consequence head (v2's verified-outcome head) and fix its history blindness.** It carries
   the v2 / transfer gains, but steers experiments into repeats of already-installed components (2-8 no-ops per
   objective): give it the per-candidate history read (CandidateAttention or EU's readout) and test it against
   counting, as here. For the live run this is the analogue of p_new separating attempt 6's repeated listings.
4. **Live needs a varying goal signal:** verifiable intermediate outcomes as hindsight goals (v3's machinery: a fixed,
   pre-declared set of verifiable outcome templates, predictions logged before outcomes) - membership never moves.
5. **History in b.** Training moved "what was installed" out of the belief (probe 0.85 -> 0.52 / 0.67); the value used
   it through the core's token states. VICReg / transition terms did not prevent it; XA finds no collapse on its
   Ornith weights - measure on the live checkpoints before investing in anti-collapse.
6. **Learned intentions (D1 §7).** The substrate exists (a goal-conditioned value over verified-outcome goals from
   CAM's own repertoire): u from that repertoire chosen by pi(u | z, g) ~ exp V(z, g | u achieved), given to Ornith as
   a digest line or through the latent bridge, graded by the realised outcome. Not built; it needs item 1 first.
7. **ServiceLab with Ornith per decision** (history-aware prior with OWN RECORDS instead of the tempered history-free
   one) when a GPU slot per decision is available; then the software / research families.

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

## 11. v6: XA's in-run goal-family head with an evidence-aware, anytime-valid authority (`runs/cam_live/lc/v6`)

Coordinator's next step (00:00), on the same protocol (8 worlds x 8 objectives x 20 decisions, paired, matched
budgets; configs/lc_cycle6.yaml = v2 + `lc.glm_authority`; code f027c09b):
* **Head** (`predict.lc.InRunGLM`): Bayesian linear regression of the executed action's verified goal reward (the
  objective's acceptance-share change) on fixed random-projection features (32 + bias) of the layer-normalised decision
  latent z_t(a), updated after every executed decision (prequential), forgetting 0.98, not reset between the objectives
  of a lifetime (one world). It decides the exploit choices: pi ~ pi0 exp(beta (mu - max mu) / sigma).
* **Authority** (`predict.lc.betting_increment` + LA's `reward.validity.BettingTest`): the off-policy,
  propensity-weighted increment of "pi_L (the head at full authority) beats pi0", x_t = (pi_L - pi0)(a_t) / p(a_t)
  r_t / B_t with the exact executed propensity p and a predictable bound B_t, |x| <= 1, E[x | past] <= 0 under H0;
  aGRAPA bets, Ville's inequality (anytime-valid). beta_t = 20 x clip(log W_t / log 20, 0, 1): no authority until the
  evidence accrues, full at W = 1 / alpha. LC's value and gate are still trained and logged but give no authority.
* Arms: v6 L (network updates on) and its twin v6 NL (network frozen; the in-run head still learns in context),
  against v2 L / NL.

**Result (8 worlds, paired; `runs/cam_live/lc/v6/report_from0.md`): a clean negative, with its cause.**

| measure | v6 L | v2 L | v6 NL (network frozen, head in context) | v6 L - v2 L | v6 L - v6 NL |
|---|---:|---:|---:|---|---|
| in-run head's ranking vs the oracle (AUC over 32 candidates) | 0.505 | - | 0.499 | | +0.006 [-0.081, 0.098] |
| authority beta (mean; by objective 0, 0, 0, 0, 0.01, 0.03, 0.02, 0.02) | 0.010 | 0.086 | 0.000 | -0.075 [-0.162, 0.003] | |
| chosen-action progress **outside experiments** | 0.044 | 0.046 | 0.036 | -0.001 [-0.003, 0.000] | +0.008 [-0.008, 0.027] |
| chosen-action progress in experiments | 0.206 | 0.204 | 0.044 | +0.003 | +0.162 [0.092, 0.232] |
| discounted verified return | 0.121 | 0.125 | 0.055 | -0.004 [-0.011, 0.000] | +0.066 [0.020, 0.110], p 0.047 |
| objectives achieved | 5 / 64 | 5 / 64 | 1 / 64 | | |

The betting wealth never grew (max log W over the 8 lifetimes 0.04; full authority needs log 20 = 3.0): the in-run
head ranks at chance. Cause: in ServiceLab the goal family's verified reward is sparse - 1 to 6 rewarded decisions
in a 160-decision lifetime - so a regression refit on "this objective's executed outcomes" has almost nothing to
fit; XA's 0.74 was on the workshop, where every executed run returns units. The anytime-valid, propensity-weighted
authority behaved as designed (no evidence, no authority, no harm: v6's behaviour equals v2's). In this environment
the informative per-decision signal is the goal-free one (did the action yield a verified outcome: v2's head, every
decision labelled), and that is what carries every gain so far - through experiments. Next: give the in-run head the
dense verified-outcome family as its target (goal relevance validated separately, as LA does), or test it on the
workshop where the goal family is dense.

## 12. v2 with an extended budget (directive 2026-11-29e: extend while progress continues; `runs/cam_live/lc/v2long`)

v2's return was still rising at objective 7 and its authority had started (beta 0.07-0.31 in objectives 4-7), so the
lifetime was extended to 16 objectives (4 passes over the train features), all arms matched (L on the GPU, its
no-update twin NL and the counting competitor R on the CPU; code 56ace9dd, configs/lc_cycle2.yaml). 8 worlds x 16
objectives x 20 decisions, paired by world (`v2long/report_from{0,8,12}.md`):

| measure | L | NL | R (counting) | L - NL | L - R |
|---|---:|---:|---:|---|---|
| objectives achieved | 14 / 128 | 2 / 128 | 2 / 128 | +0.094 [0.055, 0.133], p 0.016 | +0.094 [0.055, 0.133] |
| discounted verified return | 0.179 | 0.064 | 0.102 | **+0.115 [0.078, 0.140], p 0.016** | **+0.077 [0.039, 0.114], p 0.016** |
| same, objectives 8-15 | 0.234 | 0.073 | 0.116 | +0.160 [0.115, 0.200], p 0.008 | +0.118 [0.067, 0.179] |
| chosen-action progress, all decisions | 0.114 | 0.044 | 0.064 | +0.070 [0.050, 0.090], p 0.008 | +0.050 [0.035, 0.064] |
| ... **outside experiments** | 0.051 | 0.039 | 0.033 | +0.011 [-0.001, 0.023], p 0.148 | **+0.017 [0.007, 0.028], p 0.016** |
| ... outside experiments, objectives 12-15 | 0.056 | 0.042 | 0.034 | +0.014 [-0.009, 0.038] | +0.023 [0.004, 0.048], p 0.055 |
| authority beta (mean) | 0.215 | 0.042 | 0.008 | **+0.173 [0.036, 0.375], p 0.031** | +0.207 [0.025, 0.427] |

By objective, L's authority 0, 0, 0, 0, 0.07, 0.31, 0.03, 0.27, 0.19, 0.28, 0.49, 0.52, 0.08, 0.04, 0.49, 0.66; its
exploit-choice progress 0.03 ... 0.12 at objective 15; return 0.03 -> 0.34; objectives achieved per pass 0.25 ->
0.50 of the 8 worlds in the last objective. **With more experience the gate starts to open** (beta 0.34 in the second
half, earned from realised returns, not granted), and the exploit choices begin to beat counting the same consequence
(+0.017, p 0.016) - the first sign of step 7 outside the experiments. Against the identical network without updates
the exploit gain is not yet significant (+0.011 [-0.001, 0.023]). The value's ranking over all 32 candidates stays at
0.50: what earns the authority is the value's preference between the actions actually chosen (the gate's partial
correlation), not a global ranking. The weights of these runs are not kept (reproducible; LFS budget).

## 13. v2 extended to 24 objectives (D2 §2 experience scaling; `runs/cam_live/lc/v2xl`)

Identical to v2-long but 24 objectives per lifetime (6 passes), the same 8 worlds, matched NL and R twins (L worlds 0-5
on the GPU with the stop / resume protocol, worlds 6-7 on the CPU; twins on the CPU; code 56ace9dd). Complete: 8 of 8
worlds x 24 objectives. Paired by world, by objective block (`v2xl/report_{all,0_7,8_15,16_23}.md`):

| block | authority beta (L / NL) | chosen progress outside experiments, L - NL | L - R | return, L - NL | achieved L / NL |
|---|---|---|---|---|---|
| objectives 0-7 | 0.076 / 0.078 | +0.009 [-0.009, 0.028] | +0.014 [0.001, 0.028] | +0.071 [0.032, 0.109] | 5 / 1 of 64 |
| objectives 8-15 | 0.166 / 0.005 | +0.001 [-0.009, 0.013] | +0.008 [0.000, 0.017] | +0.150 [0.097, 0.194] | 8 / 1 of 64 |
| objectives 16-23 | **0.449** / 0.032 | -0.004 [-0.041, 0.032] | +0.003 [-0.029, 0.035] | **+0.187 [0.126, 0.240], p 0.008** | 13 / 3 of 64 |
| all 24 | 0.230 / 0.038 (+0.192 [0.068, 0.331], p 0.031) | +0.002 [-0.015, 0.018] | +0.009 [-0.004, 0.021] | +0.136 [0.092, 0.166], p 0.016 | 26 / 5 of 192 |

By objective, L's authority reaches 0.65-0.97 in objectives 15-21. Its return rises from 0.03 to 0.38. Its
outside-experiment progress stays at 0.01-0.14 with no trend.

**Reading: the experience-scaling curve splits.**
* What keeps growing with experience:
  * The verified-outcome gain over the identical network without updates: +0.071, then +0.150, then +0.187 per block.
  * Objectives achieved: 13 vs 3 of 64 in the last block.
  * The authority the gate grants: beta 0.08, 0.17, 0.45.
* What does not: the outside-experiment gain over the no-update twin does not become significant, and shrinks toward
  zero as authority grows (+0.009, +0.001, -0.004).
* The authority is earned, but using it in exploit choices does not choose better than pi0. The gate's evidence
  comes mostly from decisions the experiments chose (where the verified-outcome head is good). The value's ranking
  over all 32 candidates in exploit states stays at chance (0.51).
* So the evidence does not represent the distribution on which the authority is used. That is the off-policy gap
  the next step must close: propensity-weighted, anytime-valid evidence for the policy that will act (LA's machinery;
  v6 had it but no informative head). Step 7 outside experiments is therefore **not** established, even with
  480-decision lifetimes. Steps 1-6 and 8 (better verified outcomes, carried by the experiments) scale with
  experience.
* No weights of these runs are kept.
