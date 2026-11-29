# CAM Live 1.0: research report (deliverable 19; requirement DL-19)

This report sorts CAM Live's capabilities into four groups: implemented, validated, unsuccessful and unverified.
Each claim gives the measurement and where it was recorded. The authority is the operator specification
(`docs/CAM_LIVE_SPEC.md`). Priorities come from the two amendments of 2026-11-28 (`docs/amendments/`). Engineering
status is computed by the completion checker (`docs/COMPLETION.md`); independent verdicts are in `docs/verification/`.
Every open failure and every negative or null result, with numbers, is in `docs/KNOWN_FAILURES.md` (2026-11-29
section). This report summarises them and does not repeat them all.

Commit of record: the milestone freeze `2f55078` (section 8). Measurements made on other
commits name that commit.

## 1. The central question, and the answer so far

The specification asks whether experience makes CAM increasingly capable of learning (Final directive). **This is not
established.** On the full-size architecture, nothing measured shows CAM's own experiential learning improving its
competence:

* Agents continued over the same objectives were no better than fresh ones (CB arms C vs B, C′ vs B′; `docs/CB.md`
  §4.4, §8).
* CAM's learned score had weight 0 in every decision under the selection rule now used (CB §4.3, §9.2).
* The learned intrinsic reward never received weight: bootstrap mix 1.0, total-variation effect 0.0 (`docs/RW.md` §5;
  live attempts 2-4).
* Imagination, retrospective credit, persistent state and goal-free learning show no measured gain (section 4).

The architecture is implemented and integrated. Its learning mechanisms run and change weights: live attempt 4 made
143 learning updates with a measured behavioural change (`docs/evidence/live/planning_20261128/attempt4_plan_report.md`,
"Learning updates"). No resulting improvement has been measured.

The first real-world objective is 100 genuine voluntary members in a community CAM creates. It was pursued only
through its planning phase. Four live planning runs (368 decisions in total) reached **0 verified members**. In those
runs CAM did **no web research** (0 navigations to an address) and wrote **no notes, hypotheses or plan**
(`docs/evidence/live/planning_20261128/README.md`).

## 2. What was built (implemented and integrated)

Verified states per requirement are in section 8 and `docs/COMPLETION.md`.

| Component | Where | Default | Notes |
|---|---|---|---|
| Frozen pretrained backbone, Qwen3-4B, 4,022,468,096 parameters | `nn/backbone.py` | on | open-ended action generation (`predict/candidates.py`, the proposer in `agent.py`) |
| Experiential network, 50,953,773 trainable | `nn/model.py:ExperientialNet` | on | tokenizer, core, encoders, decision trunk, feature map, fast prior |
| Semantic adapters, 16,713,856 (LoRA 11,796,480 + bridge 4,917,376) | `nn/backbone.py` (`LatentBridge`) | on | F1: the semantic projection is fixed (`representation.train_semantic_projection: false`) |
| Heads, 6,339,785; intrinsic reward R_psi, 949,121 | `predict/`, `credit/`, `reward/` | on | **74,956,535** trainable in total, measured at `fe9460f` (`docs/evidence/DOC/param_counts_fe9460f.json`) |
| Fast Bayesian layer (Gaussian and non-Gaussian likelihoods) | `nn/fast.py` | on | |
| Continual learner: fast, frequent and slow updates, held-out guards, promotion and rollback | `credit/learner.py`, `credit/checkpoint.py` | on | F2: `optim.lr_experiential` 1e-4 |
| Intrinsic-reward meta-learning with an evidence-based promotion gate (40 placebo controls) | `reward/metalearner.py`, `reward/validity.py` | on | the learned reward is used only once promoted; it never was (section 4) |
| Imagination and multistep latent planning | `predict/planner.py`, `predict/imagination.py` | on | enters the decision through CAM's residual score |
| Retrospective credit: RUDDER, COCOA, segment credit, evidence-based estimator selection | `credit/` | on (selection stays `simple`) | |
| Persistent latent state across decisions | `nn/persist.py` | **off** | no measured benefit (section 4) |
| History-contrastive target (CT) | `predict/cpc.py` | **off** | |
| Decision loop `backbone_prior` (CB-1): the backbone's own preference is the prior, CAM's learned score corrects it behind a verified-evidence gate; hierarchical outcome-novelty factor | `predict/policy.py`, `agent.py` | on (config) | `AgentSettings`' own code default is still `thompson_policy`; `configs/cam_live.yaml` sets `backbone_prior` |
| Generator-side outcome evidence (CB2), execution residual (CB2) | `agent.py` | **off** | no effect measured (section 4) |
| Skills: induction, validation, applicability, composition | `harness/skills.py` | on | `skill.*` is not in the planning task's authorized tools |
| Goal-free learning with a learned transfer estimate | `reward/selfgoals.py` | budgeted mode | |
| Harness: browser, HTTP, sandboxed terminal and jobs, Discord, publishing, credentials broker | `harness/` | on | separated service uids, scoped egress |
| Authorization: signed live records (Ed25519), policy service, standing profile `routine-reversible-1`, retained approvals, rate limits, safety floors | `harness/auth/`, `tools/authorize_live.py` | on | |
| Live runtime, verifier service, dashboard, plan report, checkpoints, export | `runtime/` | on | |

## 3. Validated (controlled experiments with a positive, measured result)

These results come from the stated configuration and seeds. "Validated" here means the mechanism did what it is
for. It does not mean CAM became more competent because of it.

| Capability | Result | Where |
|---|---|---|
| Learned-reward promotion test controls false promotion | whole-procedure type-I error 1.0 % (iid) and 0.5 % (tied bootstrap) at a nominal 2.5 % | `docs/verification/G3_core.md` §1.1 |
| Meta-gradient pathway | finite-difference tests pass; 4 of 36 meta-updates applied from verified outcomes within one objective, at full size | G3_core.md §1; RW.md §5 |
| COCOA reference implementation | validated | requirement RC-04 (complete) |
| Credit conservation | error below 1e-6 | G3_core.md §4.1 |
| Imagination influences decisions (debug scale) | paired B4: share TV 0.056 (0.045-0.066); top choice changed in 23 of 332 decisions (6.9 %) | `docs/IMP.md` §3.3 |
| Imagined experience stays distinguishable from real experience and is never reinforced as an outcome | 7 of 7 tests | PI-10 (complete) |
| Context use can be learned by the full-size core | a value cue 8 or 96 items back is learned at lr 1e-4 (NLL 1.57 / 1.51 vs floor 2.11) and suppressed at 3e-4 (2.14 / 2.14) | `docs/PS.md` §7.1 |
| Action-generation hotfix | refused actions 18/35 → 4/39; cut-off proposals 35/36 → 1/39 | `docs/ST.md` §5.3 |
| `backbone_prior` makes the decision follow a competent prior | backbone-written choices 59/79 (Bp) vs 24/73 (B); backbone probability mass 0.56-0.98 vs 0.21-0.48; SW:rle solved in 1 decision in 2 of 2 rounds | CB.md §4.3, §4.6, §5 |
| Zero routine operator intervention (passive report) | 0 operator requests in every Bp staging objective and in live attempt 4 (92 decisions), vs 2 / 14 / 7 in attempts 1-3 | CB.md §4.6; planning README |
| A CAM-learned component takes a share of selection under the evidence gate | execution residual (EX, seed 0): weight up to 0.30, LCB 0.10 after 7 observations; TV 0.08 (max 0.34); top candidate changed in 5 of 26 decisions; seeds 1 and 2 stayed at 0 | CB.md §9.3 |
| Skill reuse is procedural speed-up | controlled, scripted traces, real Chromium: store an entry 4 → 1 decisions; record an item 6 → 1 | `docs/SG.md` §11 |
| Standing authorization removes per-item approval only where declared | approvals: 0 for 2 Discord writes, 2 deployments and 1 reused skill run under the profile; each write asks without it; G3-act probes 31 violations of 47 (round 1) → 0 of 47 → 0 of 41 → 14 of 32 (G3A-15, round 3) → AU round 4 claims 0 of 32 | `docs/AUTONOMY.md` §5, §11; G3_act.md |
| Learned transfer estimate replaces the constant | exactly Beta(1 + Σs, 1 + Σ(1 − s)) | G3_act.md §2 (AE-04 verified) |

## 4. Unsuccessful (tested; negative or null)

Grouped by the redirection's critical-path order (amendment 2026-11-28b §6). The full list, with all numbers, is
`docs/KNOWN_FAILURES.md`.

**Competent autonomous execution (rank 1)**
* Live attempts 1-4: 0 notes and 0 navigations to an address in 36 / 120 / 120 / 92 decisions.
* Attempt 4 (`backbone_prior`):
  * 77 of 92 choices were written by the backbone.
  * 56 of 92 decisions repeated an earlier action exactly; `modify_guild` with an identical description executed 7
    times.
  * 21 write attempts came inside a refusal's stated retry-after window.
  * Duplicate channels were created (Discussions ×3, Resources ×2, Announcements ×2).
  * Source: planning README, attempt 4.
* The frozen backbone alone (arm A) is not a competent autonomous agent:
  * on SW it passed 0.73, then wrote the identical file 9 more times;
  * 17 operator requests in 77 decisions;
  * it invented a credential on MECH (CB.md §4.1).
* MECH:7 and CU:record_item: 0 of 4 for every arm (CB.md §4.6).

**Escaping ineffective loops (redirection §5)**
* The outcome-novelty factor learned the lack of new results (−4.4 / −4.6 nats), but fixation persisted (CB.md §4.5).
* CPU ablation: no consistent effect (CB.md §5).
* CB2: outcome evidence was put in the generator's prompt on 3 paired seeds. Identical repeats changed by −1 / −3 /
  +1, and nothing else moved. 0 links followed and 0 searches in 18 objectives on a staging web with content
  (CB.md §9.3).
* G3-act AE-02: **failed**.

**Experience-sensitive representations (rank 2)**
* Before F1 / F2, a decision's history moved later beliefs by a median 3.3e-4 relative (vs 0.19 between decisions);
  cutting the history to the newest 3 items moved NLL by 7.0e-5 nats (G3_act.md §1.5). Live checkpoints showed
  semantic collapse (content 0.70 → 0.17 / 0.67 → 0.062; PS.md §7.2).
* Diagnosis: a training state, not an architectural inability (PS.md §7.3). The fixes F1 / F2 are applied. Their
  effect on CAM's real environment is **not established**: real targets barely need history (cutting it costs ≤ 0.026
  nats).
* The CT history target adds 0.12 nats held out, CI [−0.03, 0.27], and does not transfer (AUROC 0.47 / 0.16)
  (`docs/CT.md` §4.3).
* Persistent state: full size −0.006 (SE 0.006, 9 pairs); debug −0.005 (SE 0.003, 28 pairs) (`docs/status/PS.json`).

**Predictive understanding of consequences (rank 3)**
* Imagined values barely respond to beliefs: candidate sd 0.0012 vs particle sd 0.26 (IMP.md §4).
* Full-size imagination effect on choices: replay share TV 0.004, top choice changed 0 of 24 (IMP.md §3.5).
* The goal evaluator's Brier score of 0.240 equals the base rate (KF-X12).

**Demonstrable continual neural improvement (rank 4)**
* C vs B and C′ vs B′: no improvement (CB.md §4.4, §8).
* S amended X1 vs baseline: −1.3 (bootstrap −7.2 to 6.75, p = 0.80) (`docs/S/RESULTS.md` §10).
* Repeated staging task (debug): success fell 0.42 → 0.25, CI [−0.29, −0.04] (KF-X03).
* Proposal learning, the one learned path that changes the generator: 5 of 7 slow steps had proposal-learning rows; 3
  were reverted by its own held-out loss (4.58 → 4.63, 4.52 → 4.60, 4.60 → 4.65 nats/word) (CB.md §8).

**Rewards, credit, imagination (rank 5)**
* R_psi promoted 0 of 12 within 600-1200 debug decisions; unlearned controls 0 of 36 (RW.md §R2).
* At full size, no promotion within one objective: 17 pairs, e-value 1.0 against a threshold of 40 (RW.md §5).
* Credit, rudder minus simple: +3.4 ± 2.4 adopters (n = 5), "no detectable effect" (CR.md §3.3). COCOA credits
  nothing at full size (CR.md §5).
* Imagination, B4 paired progress: +0.019 (CI −0.052 to 0.097) (IMP.md §3.4).
* Goal-free learning, paired: −5.3 [−14.7, +5.0] (SG.md §11).

**Transfer (rank 6)**
* The real-model transfer evaluation (X2) was **not run** (S/RESULTS.md §2, §10).
* CPU diagnostic: S_q 0.86 [0.67, 0.98] / 0.97 [0.68, 1.47], no positive transfer (KF-X04).

**Skills in the real configuration**
* No skill was acquired: 0 verified progress in 32 decisions (SG.md §6.1).

## 5. Diagnosis: why CAM does not yet learn to act better

Each step below is measured.

1. **The selection used to follow a random interface walker, not the backbone.**
   * Attempts 2-3: 97 / 120 and 102 / 120 choices came from the schema walker (CB.md §1).
   * Fixed by CB-1 (`backbone_prior`, 7b9f026). In attempt 4, 77 of 92 choices were backbone-written.
2. **What the frozen generator proposes is now the bottleneck.**
   * The backbone interprets the objective as "set up a server": rename, describe, create channels.
   * It does not propose research, notes or plans, even when an address is named (PLANWEB: 2 of 4 objectives fetched
     1 page) or a content web exists (PLANDOC: 0 links, 0 searches; CB.md §8-9).
   * It does not condition on its own outcome evidence (CB2).
   * Whether reasoning before proposing (thinking mode) changes this is tested in CB §10 (section 7 below).
3. **CAM's learned components are gated on independently verified evidence, and the objectives supply almost none.**
   * The residual's gate needs about 25-30 decisions with varying, non-zero verified progress. In about 400 staging
     decisions the only non-zero values were the single solving decision of each SW objective; MECH, CU and the
     planning metric stayed 0 (CB.md §9.2).
   * The live metric (verified members) is 0 at every reading.
   * R_psi promotion, credit-estimator selection and the residual weight therefore stay at their safe defaults. This
     is by design (amendment item 1: no forcing). The consequence is that CAM's learning cannot reach behaviour.
   * The one exception is execution outcomes, which vary. There the gated execution residual earned weight (EX seed
     0); it is off by default.
4. **The generator's own learning (proposal learning) fails its held-out check at the volume available** (1-4 rows
   per slow step).
5. **Real targets need little history.** Context insensitivity was diagnosed as a training state and fixed (F1 / F2).
   On CAM's own records a history-free predictor is nearly as good, so there is little pressure to use history.

## 6. Architectural defects vs empirical limitations

* **Defects found and fixed** (each with its commit, in KNOWN_FAILURES 2026-11-29):
  * walker-dominated selection (CB-1);
  * semantic-projection collapse (F1) and lr too high for context learning (F2);
  * pairing defect of earlier "paired" comparisons (G3A-3);
  * unlearned R_psi promotion (D-RW1);
  * credit confound (D-CR1);
  * imagination posterior calibration (D-IMP3);
  * the authorization gaps of G3A-2 / G3A-15 (AU rounds 2-4);
  * runtime pause / stop handling after live attempt 1.
* **Open defects:**
  * staging validation 13 of 16 (LX-11);
  * `AgentSettings.selection_rule` code default differs from the config;
  * the redactor pseudonymises CAM's own channel ids in logs (logs only, not the learner's view);
  * `create_event` needs CONNECT, which is not in the default scope;
  * no warm start of a new run from a stopped run's learner;
  * no e-mail adapter.
  * The rest are in KNOWN_FAILURES.
* **Empirical limitations, not defects:**
  * the frozen 4B generator's repertoire;
  * the scarcity of verified signal at the agent's current competence;
  * one to three seeds per comparison, so most effects are below detection (S: "no comparison here can reach
    p < 0.05");
  * debug-scale results that do not carry to full size (imagination, credit).

## 7. Unverified or not tested

* Thinking-mode generation as a diagnostic: CB §10 (filled in section 7a below).
* Real-model transfer (X2): not run.
* A sustained live run with diverse operations (web, sandbox, deployment) and no operator responses: not run. Live
  attempt 4 used Discord and blank browser tabs only.
* Persistent storage: this machine has no persistent volume. Run data and checkpoints are lost at the end of the
  rental unless copied off the machine (final report, section 9).

### 7a. Thinking-mode diagnostic

Part of the backbone-bottleneck investigation (workstream BB, `docs/CB.md` §10 and later), in progress.

## 8. Independent verification at the milestone (G4)

`docs/verification/G4_core.md`, `G4_learn.md`, `G4_act.md`, `G4_ops.md` at `2f55078` (cut short by the operator's
redirection of 2026-11-29). Key findings that bear on this report:

* CAM's residual had weight 0 in all 86 `backbone_prior` decisions of attempt 4.
* Randomised experiments (`experiment_rate` 0.1) bypass the rule and its gate: 6 of 92 live decisions (D-G4C-1).
* CAM's `action.succeeded` predictions in attempt 4: AUC 0.43, slope -0.82, versus 0.83 for a one-line heuristic
  (D-G4C-2).
* Context use on attempt 4's final checkpoint: 5.1e-4 relative.
* The "143 behavioural changes" are 30 by the learner's own flag (G4L-1).
* CB2's seeds were not paired at decision 0 (G4L-6).
* Authorization defect G4A-1: the GraphQL comment lexer hides later fields; being fixed in AU round 5.
* No mathematical defect was found in reward, credit or the learner.

## 9. CAM's own research report

The operator asked for CAM's own research report: initial hypotheses, proposed experiments, strategy, expected
outcomes and requested resources. CAM produced none of these in four live planning runs.

* What CAM recorded is exported unedited with `cam-live plan-report` (`docs/evidence/live/planning_20261128/`,
  attempts 1-4).
* Claude Code wrote no plan, strategy, hypothesis or note on CAM's behalf, and supplied no niche, strategy or
  distribution channel.
* The resources CAM requested in attempts 1-3 are in those reports. Attempt 4 recorded only passive limitations:
  * the write-rate limit (10 per 3600 s);
  * missing CONNECT for events;
  * Discord 403 on `public_updates_channel_id`.

## 10. What the evidence suggests next (research directions, not a strategy for the task)

* Supply verified signal at the agent's competence level:
  * objectives whose independently verified progress varies within tens of decisions, so the evidence-gated learned
    components (residual, R_psi, credit selection) can engage;
  * and the gated execution residual (EX), which learns from execution outcomes that do vary.
* The generator is the bottleneck. Two unforced levers remain:
  * learning in the generator at a volume where its held-out check can pass, accumulated across objectives;
  * or a stronger or reasoning generator. Thinking mode is the diagnostic in 7a; a larger backbone would change the
    parameter budget.
* Run the real-model transfer evaluation (X2) on the current code.
* Give CAM's runs a persistent volume and a warm start, so experience accumulates across runs as the specification
  intends.
