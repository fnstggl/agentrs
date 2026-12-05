# LCL — LC's learning cycle in the live agent (directive 2026-11-30)

Code: `src/cam_live/predict/lcl.py` (heads, provider `lcl`, evidence, selection maths), `src/cam_live/lcl_agent.py`
(the agent's side), hooks in `agent.py` (propose / evaluate / select / learn / checkpoint state),
`credit/learner.py:run_providers`, `runtime/loop.py` (verifiable queries go to the verifier); environment
`eval/servicelab.py` (family SL); experiment driver `scripts/sl_accept.sh`, report `scripts/sl_report.py`; tests
`tests/predict/test_lcl.py`. Configuration section `lcl` (`enabled`, rule `agent.selection_rule: lcl`).

## What it does (one shared acquired understanding)

All heads read the decision latent z_t(a, g) = DecisionTrunk(b_t, e(a), e(g)) + CandidateAttention(e(a), H_t) of the
existing 52.7 M experiential network (no new network; CandidateAttention is part of the experiential group):

| head | predicts | trained on |
|---|---|---|
| `lcl_verified` | P(the action yields an independently verified change) — goal-free | every matured executed decision (verified positives and verified negatives; pending is no label) |
| `lcl_value` | Q(h, a, g): discounted probability that goal g is verifiably achieved | n-step targets (n = 3) over executed trajectories, bootstrapped (no gradient) from the online network; g = the objective (its verified reward) or, by hindsight, an intermediate outcome verified later in the trajectory |
| `lcl_intent` | I(h, u \| O): the verified objective return that followed achieving u | trajectories in which u was achieved (outcomes never achieved get no label) |

Provider `lcl` (frequent timescale, the continual learner's own optimizers, clipping and log) recomputes z from the
stored windows, so gradients reach the core, trunk, encoders and attention. Mechanism-relevant replay (current and
previous objective, 60 %) is mixed with retention replay. `ContinualLearner.run_providers` adds
`steps_per_decision` steps after every decision (EU's refresh recipe) besides the learner's own frequent updates.

**Verified intermediate outcomes.** Environments attach `OutcomeQuery`s with category `verifiable` to actions that
attempt an independently checkable change; the runtime asks the independent verifier (signed). ServiceLab: a
component's health check; live Discord: "a person in the server responded to a message CAM posted" (6 h),
"a person joined the server through an invite CAM created" (24 h), answered by the membership verifier with its own
credential. Activity, novelty, tool success and self-reports are never outcomes.

## Ordinary policy, experiments, authority

Rule `lcl` takes the base rule's distribution pi_base (`calibrated_residual`: Ornith's prior pooled over operation
classes, LA's calibrated residual) and tilts it by the learned utility

    U(a) = Q(a | O) + sum_u w(u) Q(a | u) + P_verified(a),   u over CAM's repertoire not yet achieved in the objective
    pi_ord ~ pi_base exp(alpha (U - E_base U) / sigma)       sigma: historical scale of realised rewards

Each decision is ordinary, a *probe* (pi_L = the same tilt at alpha_max: bounded policy-level experimentation with
the policy that will act) or an *experiment* (LC's experimental policy: an untrusted ensemble sample of U, the
verified head and the ensemble's disagreement, mixed with pi_base). The logged behaviour probability is the exact
mixture mu = e pi_X + r pi_L + (1 - e - r) pi_ord (after the floor).

Separate anytime-valid betting tests (LA's `BettingTest`), each fed only the evidence of its own policy:
consequence prediction (prequential log loss of `lcl_verified` vs a base-rate forecaster), experimental policy vs
pi_base, **ordinary learned policy pi_L vs pi_base** with x = (pi_L(a) - pi_base(a)) / mu(a) r / B (unbiased for
(V_L - V_base) / B, |x| <= 1), learned intention selection vs no intention. alpha = alpha_max x level(ordinary):
evidence earned by experiments never confers ordinary authority; probes break the starvation loop. External
permissions, spending limits, platform rules and containment are enforced elsewhere and are unaffected.

**Learned intentions → generation.** Each decision CAM scores its repertoire with `lcl_intent`, samples an intention
from (1 - lam) delta_none + lam q_learned (lam = max(intent_probe, level(intention))), holds it for 4 decisions or
until achieved, weights it in U and gives it to Ornith's proposer as a data line of the digest
(`[intention] CAM's current intention, chosen by its learned values: ...`).

## State, checkpoints, transfer

Heads are registered at build (before any load): checkpoints carry them; older checkpoints load with them fresh.
The non-neural state (evidence, reward scale, repertoire, pending decisions, intention) is agent state `lcl`:
carried in lifetime mode (pending decisions / intention / objective list emptied), reset in weights mode.

## Results (ServiceLab, live Ornith, the real runtime; `docs/evidence/LCL/`)

Learning phase, world 0, 8 matched objectives from m73.6 (code cc594b87): learning CAM 6 / 8 achieved, return 0.376;
identical network without persistent updates 1 / 8, 0.173 (+0.203 [0.104, 0.296], p 0.016); frozen Ornith acting
directly 3 / 8, 0.321. Learned utility's within-decision ranking of goal-relevant actions 0.85 (0.52 -> 0.95 after one
objective) vs 0.40; ordinary authority earned in-run 0 -> 2.9. Final architecture (L2, code 4c5412e7): 6 / 8,
return 0.393, authority 0 -> 4.0, ranking 0.86.

**Held-out transfer through the weights alone** *(2026-12-03: these "trained weights" were the weights after objective 1; with the real final weights see Re-validation: 5 / 8 and 7 / 8 vs 0 / 8)* (unfamiliar features, same mechanics; learning, experiments and
probes off; non-neural state reset; code e66b87cb): trained weights 5 / 8 achieved vs the same agent's pre-learning
weights 0 / 8; return 0.344 vs 0.152 (+0.192 [0.069, 0.307], p 0.023); ordinary progress-action rate 0.268 vs 0.172
(+0.097 [0.038, 0.161], p 0.062); learned ranking 0.78 vs 0.41, executed policy 0.79 vs 0.64; vs frozen Ornith
+0.167 [0.071, 0.275] (p 0.031).

**Other mechanics** *(re-validated 2026-12-03: measured with the weights after objective 1; the final weights transfer negatively - see Re-validation)* (world 1, 4 objectives): no transfer (return 0.194 vs 0.189, ranking 0.56 vs 0.56); the trained
weights inspect less but carry world-0 variant / prerequisite knowledge that is wrong there. Cross-domain
generalisation is not established.

Defects found by the experiment and fixed before the held-out runs: base pool ignored the backbone's sample votes;
the plain betting test froze at an early model's losses (restart mixture); at full authority the trained values
extrapolated outside the behaviour support (repeated no-op installs) - support from the backbone's raw prior
(-20 / -10 nats) plus the agent's own verified record.

**Learned intelligence in intentions and generation** *(2026-12-03: "trained" = weights after objective 1; needs re-validation)* (`scripts/lcl_generation_probe.py`, evidence
`generation_probe_w0.json`): 11 identical situations, same seeds, trained vs pre-learning weights. The trained
intention head values the outcomes (tls certificate 0.25, database 0.17-0.20; untrained flat 0.12) and chose a
different intention where there was a choice (tls certificate, a prerequisite of most components, vs database);
Ornith's generated actions followed it (first proposal install tls self-signed vs managed); choices differed in 7 / 11,
progress choices 6 vs 2. Caveat: after the first situation of a seed the agent's own history differs between arms.

**Frozen Ornith with its own earlier records** *(2026-12-03: EH = weights after objective 1; needs re-validation)* (CAM Reuse's stronger in-context baseline; digest block
`past_objectives`, 6000 chars: every earlier objective's executed actions with the environment's responses and its
independently verified result; held-out world 0, code 9e4270372): trained weights + records (EH) 5 / 8 vs frozen
Ornith + records (AH) 3 / 8, return 0.431 vs 0.236 (+0.195 [0.066, 0.304], p 0.039); vs pre-learning weights + records
(FH) +0.258 [0.192, 0.325], p 0.008 (progress actions +0.198, p 0.016). Without records the trained weights' margin
over frozen Ornith *with* records is +0.108 [-0.023, 0.214] (p 0.156): in-context history closes about half the gap,
and history and acquired weights add (E 0.344 -> EH 0.431). One world; seed noise is large (CAM Reuse: 15 / 32 vs
21 / 32 for one frozen arm). Evidence `heldout_hist_*_w0.md`.

**Correction (2026-12-03).** The "trained weights" of every ServiceLab held-out arm above (E, EH; also the weights-only
5 / 8 vs 0 / 8 and return 0.152 -> 0.344 comparisons derived from them) were the weights after the FIRST of the 8
learning objectives, not after all 8: agent checkpoints are immutable and `eval/servicelab.py cmd_run` saved every
objective to the same path inside `contextlib.suppress(Exception)`, so every later save failed silently
(`runs/cam_live/sl/main/w0/learn_L`: 8 objectives over 81 min, `agent_checkpoint` written 7 min after the start).
The comparisons are real but measure ~1 objective of learning; what 8 objectives of learning give held out is not
measured. Fixed on feat/cam-live 7d96c6adf (found by the multiscale workstream); the held-out runs have not been
repeated. *(Superseded by "Re-validation" below, which re-runs them with the real final weights.)*

## Re-validation (2026-12-03): the evidence with the weights LCL actually acquired

Branch `feat/lcl-sl-revalidate`; runs under `/workspace/agentrs-lclreval-runs` (`e66/` original code, `cur/` corrected
code); evidence `docs/evidence/LCL/reval/`. The results above are kept as recorded; this section says what each one
measured and adds the runs that measure what was claimed.

### Two defects, and what they reached

1. **Checkpoint.** `cmd_run` saved every objective to the same immutable path; all saves after the first failed
   silently. Every arm that loaded `<learning run>/agent_checkpoint` used the weights after objective 1.
2. **Verifier attribution.** `SLVerifier` answered `servicelab.healthy.<c>` from the installation's state when the
   runtime asked. When no learning step separates two actions the runtime asks after the *next* action, so a failed
   install followed by a successful install of the same component was verified positive. Measured on every run's own
   records (`scripts/sl_integrity.py`: each health label against the issuing action's result): **learning arms were
   not affected** - learn_L 0 of 80 health labels wrong, L2 0 / 65 (LCL's per-decision learning steps delay the next
   action past the query's 1 s horizon; labels measured 4-7 s after the action) - but every arm without learning was:
   NL 9 / 70, eval_F 13 / 65, eval_E 17 / 77, EH 5 / 77, FH 2 / 62, A 21 / 64 (world 1: E 7 / 38, F 6 / 29). With
   learning off nothing neural is trained on them, but they still feed LCL's in-run state (`after_learn` -> `mature`:
   the betting tests' rewards, the consequence test and reliability, and the done-repeat support rule), in every arm
   alike. Health labels never enter Ornith's prompt (OWN RECORDS carry tool responses). Fixed for family SL: a query is
   answered from the world's record of the action that issued it (query id -> action id), as `SLSVerifier` on
   feat/cam-multiscale (be8604b55); tests `tests/eval/test_servicelab_verifier.py` (fail on the old verifier).

### Integrity of the neural states

The original learning run (learn_L, code cc594b87) kept the runtime's own checkpoint at the end of every objective
(`obj<i>/checkpoints/ckpt_00000002`); obj00's weights are byte-identical to `agent_checkpoint` (sha256 of the weight
files), so these are the agent's states after each objective:

| state | checkpoint | agent decisions | experiential / heads hash | used by |
|---|---|---:|---|---|
| pre-learning (m73.6; LCL heads fresh) | `live/discord-100-planning-20261129T213850Z/checkpoints/ckpt_00000095` | 88 | 3a304c5d (source) | F, FH, NL, L's start |
| after objective 1 | `learn_L/agent_checkpoint` = `learn_L/obj00/...` | 13 | adada982 / 76c600d8 | E, EH, world-1 E, generation probe E (all earlier "trained") |
| after 4 (one pass over the 4 training features) | `learn_L/obj03/checkpoints/ckpt_00000002` | 57 | 19c4cd82 / e389ef00 | E4 (new) |
| after 8 (final) | `learn_L/obj07/checkpoints/ckpt_00000002` | 107 | a3aa2129 / 39e41576 | E8 (new), world-1 E8 (new) |

Trainable groups changed in every learning objective (experiential, heads; reward in 6 of 7). Checks on every
held-out arm, old and new: the start checkpoint is named explicitly and its decision count checked before launch;
all 502 loaded tensors equal the source's apart from R_psi's lifetime context (reset by design in weights mode); the
trainable groups' hashes are identical at the end of every held-out objective (no learning: learning off drops the
outcome buffer, so no fast-layer updates either; every learning-update record of a held-out arm - one checkpoint
promotion check per objective - has identical hashes before and after); only the `buffers` group (running statistics, R_psi's lifetime context) moves.
Non-neural acquired state is fresh at the start of each arm (weights mode); *within* an arm, LCL's evidence, LA's
calibration and the repertoire accumulate over its 8 held-out objectives in every arm alike - "learning off" means no
neural learning, not a stateless agent. From now on `cmd_run` records all of this itself (`--init-explicit`,
`--init-expect`, per-objective weight hashes, an `integrity` block) and `sl_accept.sh` refuses an eval E arm without
an expected checkpoint (`SL_INIT_EXPECT`, e.g. `objectives=8`); learning runs keep the checkpoints after objectives
1, 4 and 8 (`agent_checkpoint_objNN` + `.provenance.json`).

**Runs are not reproducible run to run.** eval_E's first objective re-run with the same weights, code and seed
(`e66/w0/eval_E1rep`) took a different path (both achieved; return 0.413 vs 0.485): live generation and wall-clock
timing make each run one sample. Comparisons are therefore paired by objective position (same world, feature,
budget; exact sign-flip p over the 8 objectives, bootstrap interval) and the curve is repeated on the corrected code.

### Held-out learning curve with the original learning run's real weights (original code e66b87cbd, world 0)

Same code, arguments, world, features and decision budget as the original eval_E / eval_F (both reused: their
starts and their unchanged weights are verified above); only the start checkpoint differs. Evidence
`reval/curve_e66_w0.md`, per objective `reval/heldout_e66_E{4,8}_vs_{F,E1}_w0.md`.

| held-out arm (weights only) | achieved | return | ordinary progress rate | incompatible installs / objective | inspects / objective | learned ranking U / executed policy |
|---|---:|---:|---:|---:|---:|---|
| F: pre-learning (m73.6) | 0 / 8 | 0.152 | 0.172 | 4.38 | 7.88 | 0.41 / 0.64 |
| E1: after 1 objective (the earlier "trained weights") | 5 / 8 | 0.344 | 0.268 | 3.38 | 4.62 | 0.78 / 0.79 |
| E4: after 4 objectives (new) | 5 / 8 | 0.403 | 0.367 | 1.62 | 3.50 | 0.82 / 0.82 |
| **E8: after all 8 objectives (new; the real final weights)** | **5 / 8** | **0.412** | **0.375** | **0.12** | **3.00** | **0.85 / 0.88** |
| frozen Ornith acting directly (eval_A, code 54da77ace) | 3 / 8 | 0.177 | 0.197 | 3.75 | 7.88 | - |

Paired differences (8 objectives; [95 % bootstrap interval], exact sign-flip p):

* **E8 - F: return +0.260 [+0.152, +0.362], p 0.008**; ordinary progress +0.203 [+0.097, +0.330], p 0.016;
  incompatible installs -4.25, p 0.008; achieved +5 objectives (p 0.062: the sign-flip floor with 5 discordant
  objectives). E8 - frozen Ornith: return +0.235 [+0.112, +0.347], p 0.016.
* E4 - F: return +0.251 [+0.121, +0.368], p 0.023; progress +0.195, p 0.031.
* **E8 - E1: return +0.068 [-0.065, +0.205], p 0.41** (not significant); progress +0.107, p 0.22; incompatible
  installs -3.25 [-4.00, -2.38], p 0.008. E4 - E1: progress +0.099, p 0.031; incompatible -1.75, p 0.047.
  E8 - E4: return +0.009, p 0.92; incompatible -1.50, p 0.031.

Continued experience **increased and then preserved** the acquired competence; nothing degraded. Most of the gain in
return and progress actions is acquired in the first pass over the 4 training features (E1 -> E4); the second pass
(E4 -> E8) adds little return but almost eliminates incompatible-variant attempts (1.62 -> 0.12 per objective) - the
weights carry the compatible variants of this world's components, which is exactly what transfers to unfamiliar
features over the same mechanics. Inside the learning run the second pass was also better than the first on the same
features (return 0.415 vs 0.337, progress-action rate 0.358 vs 0.133; with learning on). Caveat for this table: it
ran on the original verifier; its wrong labels fall mostly on weaker arms (F 13, E1 17, E4 4, E8 0 wrong of ~70), and
in arms without learning they move LCL's in-run evidence - the corrected-code replication below removes that.

### Different mechanics (world 1; original code; 4 objectives)

| held-out arm | achieved | return | ordinary progress | learned ranking U |
|---|---:|---:|---:|---:|
| F: pre-learning | 1 / 4 | 0.189 | 0.202 | 0.56 |
| E1: after 1 objective (earlier "trained") | 1 / 4 | 0.194 | 0.224 | 0.56 |
| **E8: real final weights** | **0 / 4** | **0.000** | **0.000** | **0.40** |

E8 - F: return -0.189 [-0.409, -0.032] (n 4, p 0.25: four objectives cannot reach significance). With the final
weights at the fixed full authority of these evaluations, CAM **perseverated on world 0's solutions**: `install auth
service (ldap)` - world 0's compatible variant - was 14, 9, 11 and 10 of the 16 decisions of the four objectives (44 of
64), each answered "dependency error: cache is not installed" (world 1: auth service needs cache and message queue,
and its variant is oauth), even in objectives whose feature does not need an auth service. The acquired weights encode
this world's mechanics (variants, prerequisites), not a transferable strategy, and nothing in a weights-only arm
with fixed authority overrides them. Generalisation to different mechanics is not established; at full authority the
transfer is negative (evidence `reval/othermech_e66_w1.md`). The earlier "no transfer (0.194 vs 0.189)" measured the
first-objective weights.

### Replication on the corrected code (feat/cam-live 0b4ed41cb + this branch; per-action verifier; world 0)

A new learning run L and its matched no-learning run NL (same start m73.6, objectives, mechanics, 16 decisions each;
`sl_accept.sh learn`), then held-out arms from L's checkpoints after 1, 4 and 8 objectives and from m73.6 - every
start named and checked (`SL_INIT_EXPECT`), every arm with `integrity.no_learning_verified` and `init_exact` true and
**0 wrong health labels** (L 0 / 69, NL 0 / 83, held-out 0 / 64-83). `cam_live/src` is identical across the run
commits (9f624669e..db24eaad9). Evidence `reval/curve_cur_w0.md`, `reval/learning_phase_cur_w0.md`.

**Learning phase.** L 5 / 8 achieved, return 0.346 vs NL 2 / 8, 0.260: **+0.086 [+0.004, +0.164], p 0.11** (the
original L - NL: +0.203, p 0.016; the original NL - 0.173 - had 9 wrong labels feeding its in-run evidence). Within L
the second pass over the same features beat the first (return 0.293 -> 0.398, progress-action rate 0.168 -> 0.344)
while NL stayed flat (0.241 -> 0.278, 0.241 -> 0.252); L's earned ordinary authority rose 0 -> 3.18 over the 8
objectives (NL's stays 0). During learning the acquired values act only as far as authority has been earned, so the
learning-phase comparison understates what the weights hold; the held-out arms below use them at fixed authority.

| held-out arm (weights only) | start: decisions | achieved | return | ordinary progress | incompatible / obj | inspects / obj | learned ranking U / executed |
|---|---:|---:|---:|---:|---:|---:|---|
| F: pre-learning (m73.6) | 88 | 0 / 8 | 0.148 | 0.172 | 4.50 | 7.25 | 0.45 / 0.61 |
| E1: after 1 objective | 12 | 0 / 8 | 0.259 | 0.188 | 4.75 | 1.38 | 0.66 / 0.71 |
| E4: after 4 objectives | 58 | 6 / 8 | 0.542 | 0.444 | 1.75 | 0.50 | 0.80 / 0.77 |
| **E8: after all 8 (final)** | **109** | **7 / 8** | **0.434** | **0.380** | **0.75** | **0.38** | **0.75 / 0.85** |

* **E8 - F: return +0.286 [+0.193, +0.371], p 0.008; achieved +7 objectives, p 0.016; ordinary progress +0.208
  [+0.113, +0.314], p 0.016**; incompatible installs -3.75, p 0.008.
* E1 - F: return +0.112 [-0.004, +0.220], p 0.125; progress +0.016, p 0.50; achieved 0 / 8 in both. What one
  objective of learning changed here is mostly *how* CAM acts (inspects 7.25 -> 1.38 per objective, p 0.008), not
  whether it makes progress.
* E8 - E1: achieved +7, p 0.016; progress +0.193 [+0.098, +0.302], p 0.016; incompatible -4.0, p 0.031; return
  +0.175 [+0.022, +0.329], p 0.094.
* E4 - F: return +0.395 [+0.288, +0.490], p 0.008; achieved +6, p 0.031; progress +0.272, p 0.031. E4 - E1: return
  +0.283 [+0.185, +0.365], p 0.016; progress +0.256, p 0.031.
* **E8 - E4: return -0.109 [-0.270, +0.038], p 0.26; progress -0.064, p 0.52; achieved +1, p 1.0; incompatible -1.0,
  p 0.125** - no detectable change over the second pass (point estimates slightly lower, not significant).

**The two replications together** (16 paired objectives: original code with the original learning run, corrected
code with the new one): E8 - F return **+0.273 [+0.200, +0.339], p < 0.001**, achieved +0.75 per objective (p 0.0005),
progress +0.206 (p 0.0001); E1 - F return +0.152 [+0.070, +0.233], p 0.005, achieved +0.31 (p 0.06), progress +0.056
(p 0.016); E4 - F return +0.323 [+0.234, +0.407], p 0.0001, progress +0.234 (p 0.0005); E4 - E1 return +0.171
[+0.086, +0.254], p 0.002, progress +0.177 (p 0.0005); **E8 - E4 return -0.050 [-0.163, +0.065], p 0.43, progress
-0.028 (p 0.66), incompatible installs -1.25 (p 0.002)**. Pooling mixes code versions and the old verifier in the
first half; each half stands on its own above.

### Second part (2026-12-04; `scripts/sl_reval_chain2.sh`, GPU 3)

**Different mechanics on the corrected code** (world 1, 4 objectives; evidence `reval/othermech_cur_w1.md`): F 1 / 4,
return 0.103; E8 (the corrected run's final weights) 0 / 4, 0.000, progress-action rate 0.000 vs 0.179, learned ranking
0.42 vs 0.65. The perseveration is worse than on the original code: **63 of 64 decisions were `install object storage
(minio)`** - world 0's compatible variant; world 1's is local-disk - each answered "incompatible". The changed-mechanics
detector of the targeted integrations never fired (reliability stayed 1.0 in all four objectives, beta_plan 0), and in
these evaluations authority is fixed at full. Neither LCL's support rule (it withholds the learned advantage only
from exact repeats whose verified change *succeeded*) nor anything else stops CAM from repeating an action whose
verified result was a failure fifteen times in a row. This is a robustness defect of acting at full authority on
acquired values, not only a limit of transfer: in the live agent authority is earned and can be lost, but nothing
blocks an identical repeat of a verified failure within an objective.

**Generation probe with the real final weights** (original probe code c4e076bd8, same 11 situations and seeds;
`reval/generation_probe_E8_w0.json`): progress choices **10 / 11** (first-objective weights 6 / 11, pre-learning
2 / 11); the chosen action differs from the pre-learning arm's in 9 / 11. The intention head's values are higher and
differentiated (0.35-0.39 vs a flat 0.12 pre-learning, 0.17-0.25 after one objective), but the sampled intention was
the pre-learning arm's in all 11 situations, and what Ornith generated differed in 6 / 11 - where, as in the original
probe, the arms' own histories also differ after the first situation of a seed. So with the final weights the acquired
competence shows in **selection** (which candidate is executed); "the learned intention changes what Ornith generates"
is not re-established.

**Frozen Ornith with its own earlier records, final weights** (the comparison's original code 9e4270372, matched with
the original eval_FH / eval_AH; evidence `reval/records_e9e_w0.md`):

| arm (past objectives' records in the prompt) | achieved | return | ordinary progress | incompatible / obj |
|---|---:|---:|---:|---:|
| FH: pre-learning weights + records | 0 / 8 | 0.173 | 0.156 | 1.62 |
| AH: frozen Ornith + records | 3 / 8 | 0.236 | 0.225 | 1.88 |
| EH (earlier): first-objective weights + records | 5 / 8 | 0.431 | 0.355 | 1.38 |
| **EH8: final weights + records (new)** | **6 / 8** | **0.367** | **0.335** | **0.12** |

EH8 - FH: return **+0.193 [+0.065, +0.296], p 0.039**, achieved +6 (p 0.031), progress +0.178 (p 0.039): the acquired
weights add beyond in-context records. EH8 - AH: return +0.130 [-0.006, +0.244], **p 0.094** (achieved +3, p 0.375;
incompatible -1.75, p 0.016): the margin over frozen Ornith *with* records is smaller than reported (EH - AH +0.195,
p 0.039) and not significant over 8 objectives. EH8 - EH: -0.064, p 0.61. Records on top of the final weights did not
add return here (E8 0.412 without records on e66b87cbd, EH8 0.367 with; different commits, so not paired).

**Superlearner's held-out arms from their final checkpoints** (feat/cam-superlearner + the fixed `servicelab.py`, branch
`feat/superlearner-reval` d940b3eab; starts `sl_super/w0/learn_L/obj07` decisions=109 and `learn_S/obj07` decisions=111;
all arms weights-unchanged, start exact, 0 wrong labels; evidence `reval/superlearner_heldout_final_w0.md`):

| arm | weights | achieved | return | ordinary progress | learned ranking U / executed |
|---|---|---:|---:|---:|---|
| A: frozen Ornith (original record, 70b18d86a) | - | 4 / 8 | 0.201 | 0.218 | - |
| E (earlier) / **E8** | LCL learning run, objective 1 / **final** | 3 / 8 / **5 / 8** | 0.426 / **0.371** | 0.269 / **0.269** | 0.63 / 0.71 -> **0.70 / 0.80** |
| ES (earlier) / **ES8** (pi_S at fixed weight 1) | superlearner run, objective 1 / **final** | 1 / 8 / **5 / 8** | 0.253 / **0.324** | 0.190 / **0.267** | 0.67 / 0.79 -> **0.88 / 0.90** |
| ESG (earlier) / **ESG8** (as designed) | superlearner run, objective 1 / **final** | 2 / 8 / **7 / 8** | 0.335 / **0.491** | 0.219 / **0.407** | 0.64 / 0.73 -> **0.85 / 0.89** |

ES8 - E8: return -0.047 [-0.292, +0.213], p 0.73; ESG8 - E8: +0.120 [-0.103, +0.352], p 0.36 (progress +0.139,
p 0.10); ESG8 - A +0.290 [+0.168, +0.409], p 0.008; E8 - A +0.170, p 0.078. Superlearner's verdict that its parts
"transfer worse" came from first-objective weights and does not hold: with the final weights no difference from
LCL alone is detectable (8 objectives each), and the point estimates favour the design-as-intended arm. ESG8's
search authority `level(search)` stayed 0 in every objective, so its margin is the actor's slots and memory in the
offer, not search.

### Audit: which earlier results stand

| earlier result (this file unless noted) | what it measured | checkpoint defect | verifier defect | status |
|---|---|---|---|---|
| learning phase: L 6 / 8 vs NL 1 / 8, +0.203, p 0.016; vs frozen Ornith; ranking 0.85; authority 0 -> 2.9 | learning runs (no checkpoint loaded) | no | L no (0 / 80); NL yes (9 / 70, in-run evidence) | **direction supported, size not**: corrected L - NL +0.086, p 0.11; within-run improvement and earned authority (0 -> 3.18) reproduce |
| L2 6 / 8, return 0.393, authority 0 -> 4.0 | learning run | no (its own agent_checkpoint is also first-objective, decisions=11, but no reported arm loaded it) | no (0 / 65) | supported |
| held-out E vs F 5 / 8 vs 0 / 8, +0.192 (p 0.023); ranking 0.78 vs 0.41; vs frozen Ornith +0.167 | weights after objective 1 | **yes** | yes (E 17, F 13) | **correct for 1 objective of learning, not for "trained weights"**; one-objective competence did not replicate (corrected E1 0 / 8, +0.112, p 0.125). The trained-weights claim now rests on E8: 5 / 8 and 7 / 8 vs 0 / 8, +0.260 and +0.286 (p 0.008 each) |
| other mechanics: no transfer (0.194 vs 0.189) | weights after objective 1 | **yes** | yes (E 7, F 6) | **corrected**: the final weights transfer negatively (0 / 4, 0.000 vs 0.189), perseverating on world-0 solutions |
| generation probe: intention head values outcomes, generation follows, progress choices 6 vs 2 of 11 | probe_E loaded `learn_L/agent_checkpoint` (objective 1) | **yes** | n/a | **partly**: with the final weights progress choices 10 / 11 vs 2 / 11 and higher intention values, but the sampled intention is the pre-learning arm's in 11 / 11, so "generation follows the learned intention" is not re-established |
| frozen Ornith + own records: EH 5 / 8 vs AH 3 / 8 (+0.195), vs FH +0.258; E -> EH 0.344 -> 0.431 | EH: weights after objective 1 | **yes** (EH) | yes (EH 5, FH 2, AH 8) | **partly**: final weights + records vs pre-learning + records +0.193, p 0.039 (holds); vs frozen Ornith + records +0.130, p 0.094 (not significant); records did not add return on top of the final weights |
| SUPERLEARNER.md:446-454 learning phase (L 5 / 8 vs S 5 / 8; level(search) 0) | learning runs | no | no (0 / 78, 0 / 79) | supported (one world, one seed) |
| SUPERLEARNER.md:459-472 held-out E 3 / 8 0.426, ES 1 / 8, ESG 2 / 8 and its verdict ("the remaining parts transfer worse"); :413-431 smoke "weights from sl/main/w0/learn_L" | their learn_L / learn_S `agent_checkpoint`: decisions 16 / 14 of ~110 (objective 1) | **yes** | yes (E 12, ES 2, ESG 6, A 25) | **verdict not supported** with the final checkpoints (below): ES8 - E8 -0.047, p 0.73; ESG8 - E8 +0.120, p 0.36 - no detectable difference either way; the smoke's weight source is misdescribed |
| CAM_LIVE_LEDGER.md (2026-11-30 11:10-13:05 entry) | cites eval_E | yes | yes | correction note added there |

Audit evidence: `reval/audit_lcl_original_runs.{txt,json}`, `reval/audit_superlearner_runs.{txt,json}` (every run's start
checkpoint, per-objective weight hashes and decision counts, what its `agent_checkpoint` holds, its health labels
checked against the issuing actions).

### Verdict

**With the weights LCL actually acquired, the held-out claim holds - and is stronger than reported.** In two
independent replications (the original learning run on the original code, and a new learning run on the corrected
code with per-action verification), CAM's final weights alone - learning off, non-neural state fresh, start verified
tensor by tensor, weights hash-verified unchanged - achieved 5 / 8 and 7 / 8 unfamiliar objectives over the same
mechanics vs 0 / 8 for the same architecture's pre-learning weights (return +0.260 and +0.286, p 0.008 each; pooled
+0.273 [+0.200, +0.339], p < 0.001), with more progress actions (+0.21), far fewer incompatible-variant attempts and a
learned ranking of goal-relevant actions of 0.75-0.85 vs 0.41-0.45. Continued experience **increased** competence over
the first pass (pooled 4 vs 1 objective: return +0.171, p 0.002) and **preserved** it over the second (8 vs 4: return
-0.050, p 0.43; incompatible attempts fell further, p 0.002); nothing degraded. What does not hold: competence after a
single objective (13 decisions) is weak and unreliable (5 / 8 originally, 0 / 8 in the replication; mostly fewer
inspections); the learning-phase margin over the identical non-learning agent shrinks from +0.203 (p 0.016) to
+0.086 (p 0.11) with correct labels, because during learning the values act only as far as authority is earned; and
the acquired knowledge is **specific to the mechanics it was learned in** - on different mechanics the final weights
transfer negatively (0 / 4, return 0.000 vs 0.189), perseverating on world-0 solutions at fixed authority. So CAM's
acquired neural intelligence is real, it accumulates and is retained with experience, and it transfers to new goals
over familiar mechanics; it is not (yet) a general strategy. Limits: one world, one seed per arm, runs not
reproducible step for step (the two replications are the robustness evidence), the old held-out arms ran on the old
verifier. With the final weights (second part, 2026-12-04) the competence shows in which action is selected (probe:
progress choices 10 / 11 vs 2 / 11) rather than in the intention chosen; it adds beyond in-context records over the
pre-learning weights (+0.193, p 0.039) but not significantly over frozen Ornith with records (+0.130, p 0.094);
Superlearner's "transfers worse" verdict does not hold (no detectable difference from LCL alone). On different
mechanics the corrected code repeats one failing world-0 action 63 of 64 times: at full authority nothing stops an
identical repeat of a verified failure - a defect to fix before acquired values act with high authority on unfamiliar
mechanics.

## Targeted integrations (2026-11-30, second directive)

One tilt of the base distribution (Ornith's pooled prior, LA's calibrated residual) carries every learned component:

    log pi(a) = log p_base(a) + s(a) [alpha (U - E_w U) + beta_p (A_plan - E_w A_plan)] / sigma
                              + s(a) beta_r (l(a) - E_w l)                                   (predict.lcl.lcl_policies)

s: support weights (Ornith's raw prior + CAM's verified record), w: base mass on the support. Each coefficient is
its maximum x its own betting-test level x the reliability below; probes execute `learned` (alpha_max), `plan`
(+ beta_p max) and `reward` (+ beta_r max) in equal shares, so every test collects evidence and none starves.
Tests: `ordinary` (learned vs base), `plan` (plan vs learned), `reward` (reward vs learned), propensity-weighted
with the exact logged mixture mu.

* **Meta-learned intrinsic reward -> the deployed policy.** l(a) is the raw logit of the policy head that
  `reward.inner.PolicyImprovementLoss` trains on the mixed bootstrap / R_psi reward. Each LCL decision logs
  `log_pi_l`, `res_scale` (beta_r max x support) and `res_w` (centring weights); `AdaptableSubset.forward` returns
  the deployed policy softmax(log pi_L + res_scale (l - sum res_w l)) for those rows (`reward.inner.lcl_offsets`),
  so the inner update, its KL trust region and entropy, and the pooled meta-gradient (IS-weighted verified policy
  gradient through the exact unrolled inner update into psi) all act on the policy CAM executes in its `reward`
  probes. Ornith's prior, LCL's utility, support, feasibility and evidence gating are constants of that
  derivative. The verified ledger stays the only outer signal; the existing mix / validity / placebo gates stand;
  LCL's targets never see R_psi. Not claimed: the meta-gradient does not differentiate intention choice or
  Ornith's generation.
* **Imagination -> selection and intentions.** `predict.lcl.imagined_values`: the planner's transition ensemble
  (`predict_transition`, trained on observed transitions) imagines each candidate's next belief per member; LCL's
  own Q(. | O) values it (greedy over the remaining candidates, depth min(`plan_depth`, the planner's accuracy
  controller)); A_plan = max(0, gamma^k V_leaf - Q(a | O)) is only what imagination adds beyond the bootstrapped
  value (no double counting). Intentions: the imagined continuation of each intention's first action (best
  Q(a | u)) shifts its learned value, weighted by the planning evidence. Imagined values are never labels.
* **Changed mechanics.** CUSUM of the consequence head's standardised surprise (matured verified predictions);
  a persistent change sets reliability to `adapt_floor`, which multiplies alpha, beta_p, beta_r and the intention
  share, doubles the experiment rate at most, and points LCL's replay at the newest `adapt_window` decisions; it
  recovers as surprise returns to normal. Weights and retained knowledge are never reset.

Checks: `tests/predict/test_lcl_integrations.py` (deployed-policy logp exact; meta-gradient applied to psi only;
an inner update changes the deployed LCL policy; imagination reveals a preparation action; components act only
with evidence and their tests see their own targets; surprise lowers and restores influence; state round trip).
