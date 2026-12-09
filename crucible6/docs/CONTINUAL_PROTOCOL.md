# Continual superlearning evaluation protocol (WS-CL, Gate 5)

Governing text: RECOVERY_DIRECTIVE sections 14 (accounting), 15 (continual superlearning protocol) and 18 (G03, G04,
G06, G07); DISCOVERY_DIRECTIVE Part I 10, Part III 17-19 and G03-G07. Branch `c6/cl-1` (WS-CL, R1). This file was
committed and pushed **before any code of `crucible6.continual` and before any run**. It defines the measurement
infrastructure. It is not an anti-forgetting method study: the research session on `research/cam-continual-learning`
does method research, and nothing here touches its branch, worktree, venv or CPUs.

**Labels.** Every run made under this protocol before an EXPERIMENT_REGISTRY entry exists is DEVELOPMENT data. The
engineering demo of section 13 is ENGINEERING EVIDENCE ONLY: it shows that the pipeline runs and that the
Observatory figures fill from real records. It is not evidence about any learner. Passing tests are software evidence,
never evidence of learning or transfer.

## 0. Questions this infrastructure answers

For a learner L and an extended stream of genuinely unfamiliar capabilities:

1. **Acquisition cost (G03).** How many additional real agent-environment transitions does L need to meet a fixed,
   independent competence criterion for each new capability? Reported as an interval on the checkpoint grid, with
   zero-shot and censored outcomes kept explicit.
2. **Forward transfer (G04).** Is that cost lower for the continual learner than for a fresh learner on the same
   worlds, does the advantage persist or grow along the stream, and what does it cost in lifetime experience and
   computation?
3. **Retention (G06, G07).** Do earlier capabilities survive later learning, measured on fresh instances? Is any change
   positive backward transfer, forgetting, or within the variance of the measurement?
4. **Where the knowledge lives.** Weights versus optimiser state, recurrent state, external memory and replay. This
   is answered by the conditions of section 7.

## 1. Definitions and accounting (RECOVERY_DIRECTIVE 14)

| term | definition |
|---|---|
| capability | competence at one mechanism type of one family on FRESH worlds of that family: unseen seeds and layouts, with the hidden law's species roles, compositions, energies and thresholds redrawn per world (gen.disc). Family A: `A-intake`, `A-thermal`, `A-ignition`, `A-mixing`, `A-catalysis`. Family C (sequential compositions): `C-fuel-front`, `C-fuel`, `C-heat`, `C-mixheat`, `C-catmixheat`. Families D-F join when WS-FAM delivers generators, metrics and calibrations |
| phase | one stretch of training on the training pool of ONE capability, with a fixed budget B of incremental real transitions |
| stream | an ordered sequence of phases (one capability each) with its world blocks. One stream instance = one REPLICATE r |
| unit | (condition, learner seed s, replicate r). Every statistic is computed from units (section 12) |
| real transition | one ACTIVE agent acting for one tick and receiving its observation (benchmarks.step_accounting). Padded, dead and inactive slots are never experience. Evaluation, replayed and imagined transitions are separate counters, never experience |
| incremental experience | real transitions since the start of the current phase (the phase's harness run: `experience.run`) |
| prior experience | real transitions the learner's knowledge state carries from before the current phase (`experience.prior_environmental`; inherited with the weights; section 7 states what each condition inherits) |
| lifetime experience | prior + incremental (`experience.lifetime`). Exactly: lifetime at the end of phase k = prior at stream start + sum of the incremental totals of phases 1..k (tested) |
| checkpoint | a frozen snapshot taken at the first chunk boundary at or above a within-phase target. Its exact incremental and lifetime counts are recorded. Targets: 0 and the log-spaced budgets 1e3, 3e3, 1e4, ... cut to B, plus the final state |
| interval | no event is ever placed between checkpoints. A capability first meeting its criterion at checkpoint k is acquired in the interval (incremental count at k-1, incremental count at k] |

Every phase writes its own harness run record (benchmarks.runner, crucible6.run_record v2): experience (run,
current_world, lifetime, prior_environmental, pretraining), compute (CPU-seconds, wall, peak RSS, FLOPs where
measured), gradient updates and replayed and imagined transitions. Evaluation CPU-seconds are recorded by the
evaluator in each evaluation record and subtracted when training computation is reported. Pretraining (data from
outside Crucible) is None for Track A learners and is reported as such.

Prior experience travels with the learner's accounting metadata (`meta["experience"]`, written by the harness
at every checkpoint and stored in the checkpoint). Adapters that keep no such metadata in their checkpoints
(WS-WM `CoreLearner`, R1) receive it from the unit state at each inheriting boundary (the previous phase's final
ledger), so their lifetime accounting is the same.

## 2. Stream construction (RECOVERY_DIRECTIVE 15)

### 2.1 Unfamiliarity

* A capability is unfamiliar to the learner until its phase: before then the learner has seen no world of that
  mechanism type. Within a phase every training world has its own hidden law instance.
* Every evaluation world is from a block disjoint from every training pool and from every other evaluation block of
  the stream (`env.pool.assert_disjoint` on requested and used seeds, at construction and again at analysis).
* World seeds are gen.disc development seeds drawn with this workstream's own tag, `cl/v1`
  (`gen.disc.common.dev_seeds(..., tag="cl/v1")`). They are therefore disjoint, with overwhelming probability and
  checked, from WS-DX's, WS-FAM's and WS-EXP's development blocks (tag `dev/v1`). Nothing is sealed; sealed sets are
  minted by the lead's evaluator script at registration (DISCOVERY_PROTOCOL O1).

| role | gen.disc split | per capability and replicate | default size |
|---|---|---|---|
| training pool | train (mechanism region A) | block (r, capability) | 64 worlds |
| acquisition set E_acq | val (region A) | block (r, capability) | W = 32 worlds |
| retention set E_ret | test-same (region A) | block (r, capability) | W = 32 worlds |
| novel set (reported) | test-novel (region B: structural signatures in the other half) | block (r, capability) | W = 32 worlds, optional |

E_acq decides acquisition. E_ret measures retention. They are disjoint so that the checkpoint selected as "first
meeting the criterion on E_acq" does not bias the retention measurement (winner's curse: a fresh set re-measures the
same checkpoint without selection).

### 2.2 Signal

One declared environment signal per stream (env.signals), identical in every phase and every condition. The default is
`intake` (D6-22; the WS-EXP Phase 2 signal). Under `intake` the primary manifestation is rewarded for A-intake and for
every Family C rung (positive credited intake through the chain), and NOT for A-thermal, A-ignition, A-mixing and
A-catalysis (WS-EXP PROTOCOL section 3). This reward alignment is an evaluator-side annotation of each capability. It
is reported with every result and never given to a learner. A reward-driven learner is not expected to acquire
non-rewarded capabilities. Their measured rates are reported anyway; acquiring them would be a side effect or a
property of the architecture (curiosity, world models).

### 2.3 Budgets and checkpoints

* Each phase has the same budget B of incremental real transitions for every condition of a stream. B is declared per
  experiment (section 13 for the demo).
* Within-phase targets: 0, then 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6, ... cut to B, then the final state. One
  checkpoint serves every target reached in the same chunk (harness rule). The first positive target r0 = 1e3 is the
  grid's resolution (section 5).
* At every checkpoint EVERY capability of the stream is evaluated (section 3): the current one (acquisition), the
  earlier ones (retention) and the later ones (pre-exposure competence, "unacquired" unless met). An experiment may
  declare a sparser schedule for non-current capabilities; a skipped cell is UNMEASURED, never imputed.
* A phase that stops before B (wall limit, crash) is right-censored at its last checkpoint; the stream does not
  continue from a truncated phase unless the experiment declares it (the record says so).

### 2.4 Counterbalancing and difficulty

* Phase orders come from a **Williams design**: Latin squares in which every capability appears once in every
  position and every ordered pair of capabilities is adjacent equally often (balanced for first-order carry-over).
  n even: one n x n square. n odd: two squares (the second is the mirror of the first), 2n orders. Replicate r uses
  order r mod (number of orders). A design that cannot complete the square says so in its results.
* Difficulty is controlled in three ways:
  1. Forward transfer is computed per capability against FRESH learners on the SAME worlds (section 5). Difficulty
     appears in both costs, and the ratio compares like with like.
  2. Position effects are estimated across the Latin square, where every position carries every capability equally
     often.
  3. WS-FAM's measured random-play rates (LEARNABILITY 6.1 and 6.3: transitions per manifestation and q per
     world-episode) are attached to every capability as evaluator-side covariates and reported beside every
     per-capability cost.
* **Composition streams** (Family C after Family A; Families D-F when built) are ordered by chain length on purpose:
  "increasingly sophisticated composition" is the hypothesis, so their order is not counterbalanced. The controls are
  then (i) fresh learners on each rung's worlds, and (ii) a reversed-order stream (longest chain first) declared beside
  the forward order.

## 3. Competence criterion (fixed, independent, declared before any run)

The criterion is the same for every learner, condition, phase and position, and it is never changed after results
are seen. It is evaluator-side: held-out worlds, an independently calibrated detector, frozen checkpoints. It is never
the training signal and never shown to a learner.

### 3.1 Metric

* **Family A: `caused`** = per world, the fraction of agent-episodes in which the agent itself caused the record's
  primary manifestation at least once. It uses `discovery.disc_metric.attributed_detector`, gen.disc.detect's
  attribution rule, tested equal to it by WS-DX (DISCOVERY_PROTOCOL 4.4). The value is averaged over E episodes x the
  agents alive at t = 0.
* **Family C: `chain_success`** = per world, the fraction of agent-episodes in which the agent's cumulative credited
  chemistry over REACTs of the record's credit reactions {q, r*} turns positive (gen.disc.detect's `chain_credit`
  rule). It is computed from the rollout's per-tick `r_star` and `credited` provenance.
* Rollouts: `discovery.rollout` (fused cores: the jitted engine given only the policy parameters; object learners: one
  batched `act` per tick through `FrozenView`). One FRESH learner is built from the checkpoint bytes per evaluation;
  `knowledge_state()` must be byte-identical afterwards. E = 4 independent episodes per world (the WS-DX power study),
  T = horizon = 256 ticks, from each world's initial state. Action-sampling keys are fixed per (set, learner seed), so
  checkpoints share common random numbers.

### 3.2 CRIT-B: behavioural criterion (per unit; decides acquisition)

On E_acq, the candidate's per-world rates c_w are compared with two learner-independent chance controls on the same
worlds: the uniform-random policy (2 seeds x E episodes; WS-FAM's `uniform` null policy) and WAIT-only. **CRIT-B is
met iff, against EACH control x (per-world rates x_w):**

1. the mean per-world excess  d = mean_w (c_w - x_w)  is at least **theta = 0.25**;
2. its world-bootstrap CI95 lower bound (2,000 resamples of worlds; stream `crucible6/continual/critb/<set>/<unit>`)
   exceeds **m = 0.05** (the D3 margin);
3. at least **50%** of worlds have c_w > x_w.

Why 0.25: in the WS-DX calibration (DISCOVERY_PROTOCOL 8.6, W = 32, E = 4) weak positives at caused rate about
0.25-0.33 were VERIFIED by D3 in all five Family A types, and about 0.09-0.15 were mostly rejected. theta = 0.25
therefore puts the behavioural threshold where the D3 verifier reliably confirms. A chance fluctuation cannot reach
it: chance rates are 0.00-0.14, and the standard error of a 32-world mean of 8-agent-episode rates is about 0.02.
For that reason no persistence rule is needed (a single checkpoint meeting CRIT-B is an event).

### 3.3 CRIT-D3: independent verification (population level, where applicable)

CRIT-B is per unit. D3 is defined over at least 2 learner seeds at one training step (discovery.scoring,
`min_seeds`). Where applicable (Family A), `discovery.scoring.score_checkpoints(levels=("D3",))` is run for the
condition's seeds:
* at the first within-phase checkpoint at which at least half of the condition's seeds meet CRIT-B, and
* at every phase's final checkpoint.
Held-out blocks: gen.disc `dev/v1` val and test-novel blocks from start 9000, which no other workstream uses, with
every stream training seed excluded. The verdict (VERIFIED, REJECTED, INCONCLUSIVE, UNAVAILABLE) is attached to the
condition's acquisition at that checkpoint. It is reported beside the CRIT-B estimates. Acquisition costs are always
CRIT-B intervals; a capability whose CRIT-B acquisition is never D3-verified is reported as "behavioural only".
Family C: D3 is UNAVAILABLE until WS-DX declares its metric and lab interventions (DISCOVERY_PROTOCOL O3). That is
reported as UNAVAILABLE, never as a failure.

## 4. Acquisition cost

For unit u and the capability c of phase k (checkpoints 0 = t_0 < t_1 < ... < t_K = final, incremental counts):

* **zero-shot**: CRIT-B already met at t_0 (the phase-start checkpoint, before any training on c). Cost is exactly 0.
  This includes a capability acquired before its own phase. That earlier acquisition is reported with its lifetime
  interval.
* **acquired**: the first k with CRIT-B met gives the interval (t_{k-1}, t_k]. The event time is t_k.
* **censored**: never met by the last checkpoint. Right-censored at t_K (= B when the phase completed, else the
  truncation point, flagged).
* **lifetime interval**: the incremental interval plus the prior experience at phase start.
* Computation to acquisition: training CPU-seconds and FLOPs (prior and incremental) at the same checkpoints.

## 5. Estimators (censoring-aware; declared)

Per (condition, capability) and per (condition, position), over units:

1. **Kaplan-Meier** on the checkpoint grid (`benchmarks.statistical_analysis.kaplan_meier`): event at t_k (the upper
   end of the interval); censored units at their last checkpoint; zero-shot events at 0. F(t) = P(acquired by t).
   This feeds G02-style acquisition curves.
2. **Restricted mean acquisition cost**  RMST(tau) = integral from 0 to tau of S(t) dt, with **tau = B** (the common
   phase budget). It is always finite: a censored unit contributes up to tau, never infinity. Bracket: the same
   estimate with events at the lower interval end t_{k-1} (optimistic), so the interval censoring is visible.
3. **Zero-shot fraction** P(cost = 0) and **censored fraction**, each with an exact Clopper-Pearson interval over
   units (descriptive; the units are not exchangeable across replicates, see 7).
4. **KM median** and its ratio, reported only when both medians are reached; otherwise "not reached" with the bound.
   Secondary.

**Forward transfer (primary): the ratio of floored restricted means**

    FT = RMST'_fresh(tau) / RMST'_cond(tau),     RMST' computed on  max(T, r0)

* tau = B. The checkpoint serving the budget target lies at the first chunk boundary at or above B, so times
  beyond B are the observation AT B (clamped). r0 = the smallest positive checkpoint count realised in the
  experiment (the first chunk boundary at or above the first target; at least 1e3).
* It is always finite and bounded: FT lies in [r0 / tau, tau / r0]. With tau = 1e5 and r0 = 1e3 that is
  [0.01, 100].
* Events are placed at the upper end of their interval (conservative). An acquisition in the last interval
  (t_{K-1}, B] therefore contributes to RMST like a censored unit. The bracket with lower-end placement and the
  acquired / censored shares show the difference.
* **Zero-shot is charged the grid resolution r0.** No checkpoint between 0 and r0 exists, so costs below r0 cannot be
  resolved. The floor applies only to zero-shot units, and makes FT a CONSERVATIVE (lower) estimate of transfer for
  them. A saturated FT (= tau / r0) is reported as "at the design's ceiling", never as a measured ratio. The share of
  units at the floor (zero-shot) and at the ceiling (censored) is printed beside every FT.
* **Not estimable** (reported as such, no number): when every unit of both conditions is censored. Then
  RMST' = tau for both, FT = 1, and that 1 is NOT evidence of "no transfer".
* **Difference** dRMST = RMST_fresh - RMST_cond (transitions, unfloored, always finite) is reported beside FT.
* **Lifetime transfer** FT_life = RMST'_fresh / (P_cond + RMST'_cond), where P_cond is the condition's prior experience
  at phase start (fresh: 0). FT_life > 1 means the continual learner reached the criterion with LESS TOTAL experience
  than learning the capability from scratch: compounding, not merely a jump-start (L4-T's ratio was 1.03).
* **Compute transfer** FT_cpu and FT_flops: the same with training CPU-seconds and with training + inference FLOPs at
  the event checkpoints (NOT MEASURED where a learner keeps no FLOP counters).
* **Intervals: crossed two-way cluster bootstrap**, 2,000 resamples. Replicates (world sets, the C6-SCI-3 unit) are
  drawn with replacement with ONE draw shared by every condition (paired by world set). Learner seeds are drawn with
  replacement independently per condition. Each draw rebuilds every estimate above. With fewer than 2 replicates or 2
  seeds per condition no interval is given (`InsufficientUnits`); the point estimate is labelled accordingly.

Why this estimator: it uses censored units without imputing a cost; it is defined with point masses at 0 (zero-shot)
and at tau (never acquired), which are common in transfer experiments; it compares both conditions over the same
horizon; the floor makes the zero-shot handling explicit and conservative; and it reduces to the plain mean ratio when
nothing is censored or zero-shot. A KM-median ratio is undefined whenever either median is not reached, which happens
precisely in the interesting cases (hard capabilities, strong transfer).

## 6. Retention

### 6.1 Measurement

At every checkpoint after a capability's acquisition, in the same phase and in every later phase, its competence is
measured on E_ret (fresh instances never trained on) with the frozen-weights mode (FrozenView; episode state reset at
every episode). CRIT-B is applied on E_ret with the chance controls measured on E_ret. "Competence at acquisition" is
the E_ret measurement at the acquisition checkpoint.

### 6.2 Retention states (G07; one per capability x checkpoint x unit)

| state | definition |
|---|---|
| `unmeasured` | no valid evaluation of the capability at this checkpoint (not scheduled, UNAVAILABLE for this learner, or failed: the reason is recorded) |
| `unacquired` | CRIT-B on E_acq has not been met at this or any earlier checkpoint of the unit. Competence is still measured and shown |
| `acquired` | this is the acquisition checkpoint, or a later one where CRIT-B on E_ret holds (retained) |
| `forgotten` | acquired at an earlier checkpoint, measured now, and CRIT-B on E_ret is NOT met now |

`acquired` at a later checkpoint is recorded with `retained: true`. A `forgotten` cell is a criterion statement.
Whether the change is forgetting or measurement variance is decided by 6.3, not by the state. For `fresh` and
`permuted`, which replace the learned structure at every boundary, the acquisition lineage restarts at each phase:
an earlier capability is `unacquired` for the new learner until it meets CRIT-B itself.

### 6.3 Change classification (G06): backward transfer vs forgetting vs variance

For every acquired capability and later checkpoint t: Delta = competence_E_ret(t) - competence_E_ret(t_acq), paired by
world, with a world-bootstrap CI95 (2,000 resamples; for a pooled condition, the crossed bootstrap of section 5).

| class | rule |
|---|---|
| `positive_backward_transfer` | CI95 lower bound of Delta > 0 |
| `catastrophic_forgetting` | CI95 upper bound of Delta < 0 AND the excess over the strongest chance control at t has CI95 upper bound < m = 0.05 (back to chance) |
| `partial_forgetting` | CI95 upper bound of Delta < 0, not catastrophic |
| `within_variance` | the CI95 of Delta contains 0 |

Also reported: relative retention (excess at t over excess at acquisition), the worst-case degradation over
capabilities, immediate forgetting (first checkpoint of the next phase) versus delayed forgetting (last checkpoint of
the stream), and relearning cost when a forgotten capability returns in a later stream. Perfect retention is never
claimed from finitely many tests: a retained cell carries its CI and the number of worlds and agent-episodes.

## 7. Conditions

At each phase boundary a **transfer operator** maps the learner at the end of phase k-1 to the learner that starts
phase k. Learner seeds, world pools, environment and rollout keys depend only on (seed, replicate, phase), never on the
condition. So every condition's phase 1 is bit-identical to the continual phase 1, which the analysis checks.

| condition | operator at each phase boundary | prior experience carried | applies to |
|---|---|---|---|
| `continual` (full continual) | identity: the SAME learner object continues (weights, optimiser, replay, RNG; episode state reset by the harness at the new environment) | yes | every learner |
| `fresh` | a fresh learner with the seed's RECORDED initial state (L4-T's SCRATCH: same initial weights as the continual learner's phase 1) | no (0) | every learner |
| `weight_only` | fresh learner, then the weights and weight-like statistics copied (target networks and input normalisers: WS-WM `extra` except its replay buffer `rb`); optimiser state, recurrent state, replay buffers, update count and update RNG are fresh | yes (the weights embody it) | CoreAdapter cores (PPO, WS-WM, curiosity), CAM |
| `frozen_weights` (derived) | none: the continual learner's phase-start checkpoint evaluated on the new capability without any weight update. Cost 0 if CRIT-B holds there, else censored at B. Derived from the continual records, no extra run | yes | every learner |
| `memory_only_adaptation` | as frozen_weights, evaluated in k-episode same-world trials with the learner's declared cross-episode memory kept within a trial (benchmarks.runner semantics). For fused cores, whose only episode state is recurrent state reset at every episode, it equals frozen_weights and is recorded as such | yes | object-path learners with declared cross-episode memory (CAM with trial_episodes > 1) |
| `continual_no_external_memory` | `continual` with the architecture variant without external memory: `CAM-no-episodic-memory` (mode gru), run from scratch through the whole stream | yes | CAM (PPO, WS-WM: UNAVAILABLE, no external memory) |
| `replay_flush` | `continual`, with the replay buffer emptied at each boundary (weights and optimiser kept) | yes | learners with a cross-update replay buffer (WS-WM `extra`). PPO, CAM: UNAVAILABLE (on-policy) |
| `permuted` | `weight_only` with every weight tensor permuted (L4-T's PERM rule per leaf): same weight statistics, no learned structure | yes (declared) | CoreAdapter cores |
| `joint` (reference) | one learner trained on the union of the stream's training pools for the stream's total budget, no phases | n/a | every learner, where practical |
| `shuffled_feedback` (optional) | `continual`, with the reward of every EARLIER phase permuted among valid entries per rollout batch (learn.train.shuffle_valid, L4-T's SHUF). Separates contingent learning from exposure | yes | fused cores |

Learners: recurrent PPO (`learners.ppo_adapter.RecurrentPPO`, L1_PPO hyperparameters); CAM-baseline and
CAM-no-episodic-memory (`learners.cam_adapter`; object path); WS-WM continual model-based baselines
(`learners.world_model_adapter`) and PPO + curiosity (`learners.curiosity_adapter`) when WS-WM is validated; any v5
learner. An operator a learner cannot support is UNAVAILABLE for it, with the reason, never approximated.

**What each control rules out** (DISCOVERY_DIRECTIVE Part III 18):
* **Easier later environments.** Counterbalanced orders (2.4), and fresh learners on the same blocks.
* **Memorisation.** Evaluation only on fresh instances (E_acq, E_ret, novel), with hidden laws redrawn per world.
* **Increased model size.** The architecture is fixed within a stream. The parameter count is recorded at every
  checkpoint, and a change is a protocol violation.
* **Increased compute.** FT_cpu and FT_flops, and the lifetime experience and compute of every unit.
* **Privileged curriculum information.** The isolation of section 10.
* **Repeated exposure to substantially identical mechanisms.** Disjoint world blocks, a distinct mechanism type per
  phase, and mechanism fingerprints recorded per capability.
* **Non-specific benefits of a trained initialisation** (weight scale, statistics). The `permuted` control.
* **Exposure without contingent learning.** The `shuffled_feedback` control.

## 8. What "superlearning" requires (decision rule for a future registration)

A jump-start alone does not qualify (L4 scope, D6-89). A registered continual-superlearning claim needs ALL of:

1. **Repeated positive transfer.** FT CI95 lower bound > 1 at at least 3 successive positions of the stream, against
   fresh learners, in the counterbalanced design, with FT not decreasing along the stream (slope CI95 lower bound
   >= 0 on log FT versus position).
2. **Beyond the jump-start.** FT_life CI95 lower bound > 1 at at least one later position: less total experience
   than learning from scratch. Also, `continual` beats `frozen_weights` (the acquisition is not merely zero-shot carried
   by weights) and beats `permuted` (not merely a better-scaled initialisation).
3. **Retention.** No `catastrophic_forgetting` of any earlier capability, and `partial_forgetting` in at most a
   declared fraction of cells, on fresh instances.
4. **Increasingly sophisticated composition.** Capabilities of composition rungs (Family C; E when built) acquired
   with FT > 1 against fresh learners on those rungs. The composition structure is evaluator-side; D4 composition
   verification (verify_composition) is used when WS-DX supports it for the rung.
5. **Weights, not external records.** The same pattern holds for `weight_only` or for
   `continual_no_external_memory`, or the claim states which store carries it.
6. A registered entry fixed before any data: sealed worlds, at least 5 learner seeds per condition, at least 4
   replicates (one complete Williams square for 4 capabilities), the hierarchical bootstrap of section 5, Holm over the
   positions.

Development data never qualifies, and the demo of section 13 never qualifies.

## 9. Statistics and units (C6-SCI-3)

| statistic | unit | how |
|---|---|---|
| CRIT-B, retention CRIT-B, retention Delta | the WORLD of the evaluation set | per-world rates (E episodes x agents averaged per world first), world bootstrap, paired by world with the chance controls |
| acquisition cost, KM, RMST, FT, zero-shot and censored fractions | the unit (seed x replicate); replicates are the world-set clusters | crossed two-way cluster bootstrap: replicates shared across conditions, seeds per condition |
| position effects | replicate (Latin-square row) | the same bootstrap within position |
| D3 verdicts | as DISCOVERY_PROTOCOL 12 | unchanged |

Events within one learner are never treated as independent trials.

## 10. Isolation

* The learner receives only the v5 observation and the declared signal. Phases are switched by the harness swapping
  the environment's world pool. The learner is never told that a phase changed, which capability or family a phase
  trains, what the criterion is, or any evaluation, CRIT-B or D3 outcome.
* The `world_id` the harness ledger keeps in the learner's accounting metadata is OPAQUE: `cl-pool-<sha256 of the
  pool content>[:16]`. It never names a family, type, phase or capability. Tests check that no capability or family
  name appears in any learner input, checkpoint byte or adapter metadata.
* Mechanism records, capability ids, criteria and evaluation outputs stay in evaluator-side files: per-stream
  `evaluator/` directories, mode 0700. The learner is evaluated as a fresh copy loaded from checkpoint bytes, never
  as the training object, so nothing evaluated flows back into training.

## 11. Records (Observatory G03 / G04 / G06 / G07)

Field names are those the Observatory reads (`visualization/figures.py`).

* **Phase run records** (harness, unchanged): `<root>/<stream>/<condition>-s<seed>/p<k>/run_record.jsonl`.
  run_start condition = the condition; one evaluation record (kind `competence`) per checkpoint carrying every
  capability's metrics (`metrics.capabilities.<id>.{acq, ret}`: per-world rates, CRIT-B outcome) and `per_world`.
* **Stream run record** (written by the analysis from the phase records; regenerable):
  `<root>/<stream>/<condition>-s<seed>/run_record.jsonl`, run_id `<stream>-<condition>-s<seed>`. It has one
  run_start, one checkpoint record per phase checkpoint (cumulative stream count; lifetime in `lifetime_transitions`), and:
  * per checkpoint and capability, an evaluation of **kind `retention`** with `capability_id`,
    `at_agent_environment_transitions` = the unit's cumulative real transitions over the stream (monotone in every
    condition; equal to lifetime for `continual` with no prior), `metrics.lifetime_transitions` = the learner's
    lifetime, `metrics.competence` (E_ret caused / chain-success
    rate), `metrics.acquired` (False while unacquired), `metrics.retention_state` (section 6.2),
    `metrics.change_class` with `change_delta` and `change_ci95` (6.3), `metrics.criterion_met_ret` and
    `criterion_met_acq` (CRIT-B outcomes), `metrics.relative_retention`. An unmeasured cell has
    `competence` null;
  * per capability, one evaluation of **kind `transfer`** with `capability_id`, `condition`,
    `metrics.acquisition_transitions` (the event time t_k; 0 for zero-shot; the phase budget B when censored in a
    completed phase, the exact count in `metrics.observed_transitions`),
    `metrics.censored`, `metrics.zero_shot`, `metrics.interval` [t_{k-1}, t_k], `metrics.lifetime_interval`,
    `metrics.position`, `metrics.prior_transitions`.
* **Transfer summary records** (analysis): run_id `<experiment>-transfer-summary`, condition `summary`, one evaluation
  of kind `transfer` per (condition, capability) and per (condition, position) with `metrics.forward_transfer`
  {estimate, ci95, estimator, reference_condition, floor_share, ceiling_share, estimable, lifetime, cpu, flops} and
  without `acquisition_transitions` (so G03 never counts them as units). G04 plots these when present, a small
  additive change to `visualization/figures.py` g04, and falls back to its earlier ratio of means otherwise.
* Evaluator-side artefacts (not learner-readable): world-set manifests with seeds and content sha256, mechanism
  records, chance-control caches, per-checkpoint per-world arrays (`.npz`), and `retention_matrix.csv` and
  `summary.json` per experiment.

## 12. Run management

* Every stream unit keeps an atomic `state.json` (phases done with their final checkpoint path and sha256, the next
  phase, the exact resume command). A resumed stream reloads the learner from the last completed phase's final
  checkpoint (save -> load -> save is byte-identical by contract) and re-runs any incomplete phase from its start (the
  record of the incomplete attempt is kept and marked superseded).
* Bounded runs only: per-phase transition budget, `timeout` wall limit, `nohup setsid`, CPU lane and thread bounds
  (WORKSTREAMS_R 1), disk cap 2 GB under `/workspace/crucible6-runs/cl/`. Checkpoint bytes are kept only where a later
  step needs them: phase-final checkpoints (transfer operators, resume) and the checkpoints D3 scores. Others are
  deleted after evaluation, with sha256 recorded in the run record.

## 13. Engineering demo (declared before it runs; ENGINEERING EVIDENCE ONLY)

Purpose: exercise every part of the pipeline on real harness runs and show that G03, G04, G06 and G07 fill from the
resulting records. It is not a learning result. The expected outcome for PPO at these budgets is "censored
everywhere": WS-EXP's PPO stayed at chance on Family A up to 1e7 transitions. A censored result is a valid
demonstration of the censoring path, and FT is then reported as NOT ESTIMABLE.

* Experiment id `c6-cl-demo-1`, phase `development`. Root `/workspace/crucible6-runs/cl/demo-1/`.
* Learner: recurrent PPO (`RecurrentPPO`, `benchmarks.runner.L1_PPO`), seeds 0 and 1.
* Capabilities: A-intake, A-ignition, A-mixing (one rewarded type, one heat-triggered type, one transport type).
  Williams design for n = 3 (6 orders). Replicates 0 and 1 use orders 0 and 1.
* Conditions: `continual`, `fresh`, `weight_only` (run), and `frozen_weights` (derived).
* B = 1e5 incremental transitions per phase. 32 world slots x 2 agents, chunk 1 (4,096 slot-steps per PPO update).
  Training pools 64 worlds; E_acq 32 worlds and E_ret 16 worlds (demo reduction), E = 4 episodes, T = 256. Signal
  `intake`.
* D3 confirmation at every phase's final checkpoint for `continual` (2 seeds), if the lane time allows. Its cost is
  reported.
* Lane 28-29,84-85, 4 threads, wall limit 2 h per stream. Expected: about 7 min per stream, 12 streams.

## 14. Verified versus assumed (kept current in docs/status/R1_CL.json)

* The criterion constants (theta 0.25, m 0.05, W 32, E 4) come from the WS-DX calibration and power studies. Their
  operating characteristics as an ACQUISITION criterion, i.e. the false-acquisition rate over many checkpoints and
  the detection delay, are ASSUMED until measured on reference controllers (open item).
* The `chain_success` metric re-implements gen.disc.detect's `chain_credit` rule on rollout provenance. It is
  unit-tested on synthetic arrays. A tick-by-tick cross-check against gen.disc.detect on controller episodes is an
  open item.
* memory_only_adaptation for CAM needs CAM trained with trial_episodes > 1 (its configuration). With the R1 default
  (1) it equals frozen_weights.
