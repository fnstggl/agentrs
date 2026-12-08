# R2-ROUTE on X3 (VFML — Versioned Factored Mechanism Library)

Reviewer: R2-ROUTE (session 2). Lens: task-agnostic routing and context inference, privileged-information leaks,
contradictory evidence, change-and-return, observationally indistinguishable regimes, mixed-context batches,
single-example inference. I authored no proposal. Target: `proposals/X3/` (PROPOSAL.md, proto/, refs_verified.md,
proto/results/) as committed at `2d9815f6c` and unchanged in the worktree. X3's code was imported read-only;
X3's saved seed-0 v2 library was loaded, never modified.
Checks: `reviews/R2/checks/R2-ROUTE_on_X3_*.py`. Outputs are saved next to each script as `.out` / `.json`. Each
ran on CPU 48 with 1 thread and took ≤ 6.5 CPU-min.
Tags: [EMP-ours] = my checks; [EMP-X3] = X3's own result files; [CODE file:line] = X3 proto at `2d9815f6c`.

---------------------------------------------------------------------------------------------------------------

## 0. Verdict

**Within its lane, VFML is the most honest proposal on routing.** The online learner never receives task ids, task
boundaries, mechanism ids or context codes. `truth` reaches `observe()` only to fill bookkeeping counters
(`counts`), which only the purity and identification-accuracy metrics read [CODE fml.py:189-194, 493-505;
run_main.py:61-75]. In a well-specified world the online latent-cause inference really works end to end. In my
change-and-return check (A→B→C→A→B→A, no labels) it reacquired a returning version within 0–18 steps, and online
routing accuracy was ≥ 0.97 in every segment after the 20-step start-up [EMP-ours].

**But the headline retention, composition and planning numbers are oracle-segmented, not end-to-end.** Every
past-context, unseen-combination and planning number calls `identify()` on a 30-transition window. The evaluator
draws that window from exactly one target context, under the same exploration law as the probes
[CODE run_main.py:41-54, 163-169, 187-197]. This window hands the learner two things for free:

- a regime boundary and context purity;
- the coverage of the probe distribution.

When I remove these, the method degrades sharply, on X3's own saved library:

- **Window straddles a change.** When half the window comes from the previous context, identification accuracy on
  the changed variables falls from 0.95 to 0.48.
- **Mixed-context batch.** Only 1.3% of contexts get all six variables right.
- **Online routing in X3's own main run.** Accuracy is 0.44 in the first 5 steps after a switch. All six variables
  are jointly correct on only 63% of steps.

**There is also a hidden incorrect reuse.** Seed 0's "exactly 18 modules = true count" includes one permanent
incorrect mechanism reuse and one duplicate.

**On indistinguishable regimes VFML is confidently wrong.** It puts posterior 0.99 on the wrong version where the
window carries zero information.

---------------------------------------------------------------------------------------------------------------

## 1. Central claims and guarantees, restated precisely

| id | claim (X3 wording condensed) | exact assumptions (from Appendix A and the code) |
|---|---|---|
| T1 | Streaming commits to a version equal the batch NIG posterior on the transitions committed to it, independent of order and batching | Fixed, immutable feature bank. Holds **given the assignment** of transitions to versions; the assignment itself is path-dependent. Floating point: summation error (measured ≤ 3.1e-15 relative) [EMP-X3] |
| T2 | An untouched version predicts identically later. End-to-end error ≤ error at t1 + P(identification ≠ v)·L_max | Deterministic numerics. "Untouched" excludes every commit, so a *returning* mechanism re-routed into v revises v (§4.3). The bound is only as good as P(identification), which is measured only with oracle-segmented windows |
| T3 | P(variable j misidentified **and** its window carried Bhattacharyya evidence ≥ η) ≤ Σ_j (M_j−1) e^{−η}. Error "falls exponentially in the evidence an identification window carries" | (i) library predictives equal the true conditionals (A5 + enough data; X3 states that misspecification adds an unbounded term); (ii) the window comes from **one** version (no change inside it); (iii) inputs are predictable. It is a joint bound with the evidence event, so it says nothing when η ≈ 0 |
| T4 | E[# false spawns per variable] ≤ N e^{−τ_new} while no change happens | **Bayesian** well-specification: the active version's posterior predictive is the true law of y. This needs Gaussian noise from the prior's family and a mean function in the class. The prior must be matched (check_T4 sets α = σ²/s_w² and b0 = 19σ² from the generator) |
| T5 | Modules ≤ Σ_j M_j^visited + J N e^{−τ} + post-change duplicates − merges. Task-level mixtures need ≥ #contexts. T5b is a lower bound | A5, A6, T4's null |
| T6 | Objective-agnostic planning: \|V − V̂\| ≤ γ R_max Σ_j ε_j/(1−γ)² | ε_j uniform over the state-action pairs the policies visit. F6 (off-support) is excluded |
| T7 | A single least-squares model on two regimes converges to their mixture | Same input law, a class containing both |

Empirical claims tested here: retention, composition and planning (§6.1, §6.2, §6.6); "VFML allocates exactly one
version per mechanism" (§6.3; claimed only for the well-specified world, but C-X3-10 says "exactly 18 = true count
on seed 0"); "reversible merges" (§1 Q2, §2.2, §2.4 step 5).

---------------------------------------------------------------------------------------------------------------

## 2. What the learner was given, per result (read from the code)

Common to every result:

- **Given:**
  - the factorisation into J = 6 typed state variables, one group per variable;
  - the in-degree bound k = 2, which matches the generator (every true parent set lies in the candidate class);
  - noise-prior hyper-parameters a0 = 20 and b0 = 0.05, tuned on dev seed 100 of the same generator family;
  - a Markov, fully observed state.
- **Not given:** the true parent sets (all 21 sets with |P| ≤ 2 are enumerated), mechanism ids, context codes, task
  ids and segment boundaries. `observe()` has no boundary argument [CODE fml.py:199-228].

| result (X3 section) | extra information at evaluation | classification |
|---|---|---|
| current-context NMSE (§6.1, §6.6) | none: online active versions after 100 steps of the segment [CODE run_main.py:152-156] | **end-to-end online**, but measured only at the end of each segment (after the detection delay) |
| modules, growth, purity, events (§6.1, §6.6) | truth labels read only by the metric | **end-to-end online** |
| past-context NMSE, retention over time, worst context, id-acc (§6.1, §6.6) | an evaluator-made, **context-pure** window of 30 transitions from the target context. Its exploration law (OU policy, uniform resets) equals the probes' [CODE run_main.py:41-54, 163-169] | **oracle-segmented** (boundary + purity + coverage oracle; no identity oracle) |
| unseen-combination NMSE (§6.1, §6.6) | the same window, from an unseen combination | **oracle-segmented** |
| planning scores (§6.2, §6.6) | the same window; the reward function is given (legitimate: an objective at decision time). The assignment is fixed for the 25-step episode with no re-identification [CODE run_main.py:187-197]. Baseline FQI gets 3000 reward-labelled in-task transitions | **oracle-segmented**; the model is never re-identified when CEM drives the state off the window's support |
| T4 check (§6.3) | a world drawn from the learner's own feature map, parent sets and prior; i.i.d. inputs; matched prior [CODE check_T4.py:21-28] | end-to-end online in an **oracle-specified** world (by design) |
| stress tests (§6.5) | as E1; hidden-variable truth relabelled for bookkeeping only | online + oracle-segmented windows |
| persistence (§6.4) | — | n/a |

**Level in the directive's §15 progression.**

- Online learning sits between Level 3 and Level 4. Parent structure is unknown (enumerated under a known
  factorisation and in-degree bound), context is latent and inferred, and outcomes are not delayed.
- The reported retention, composition and planning metrics add an oracle segmentation. They should be labelled
  "Level 3–4 with oracle-segmented identification windows".

**The baselines are context-blind.** JointRidge, ForgetRidge and MLP+replay cannot condition on recent history;
they only absorb or fine-tune on the window. TML is the only routed baseline. Three comparators are missing:

- an oracle-context per-variable library (an upper bound that separates routing error from model error);
- a history-conditioned network (in-context inference from the last k transitions);
- a change-point-aware single model.

---------------------------------------------------------------------------------------------------------------

## 3. Strongest objections

**O1. The headline metrics are oracle-segmented. The end-to-end routing that X3 does measure (current context, at
segment end) hides the transient, and the transient is large.** I reconstructed the online active version of every
variable at every step of X3's own main run, seed 0 v2, from its saved complete event log (179 events) and
provenance, with zero compute (`R2-ROUTE_on_X3_online.py`) [EMP-ours]:

| quantity | value |
|---|---|
| online routing accuracy per variable | 0.991, 0.988, 0.993, **0.655**, 0.997, 0.986 |
| all six variables jointly correct | **0.63** of steps |
| accuracy 0–5 steps after the variable's own switch | **0.44** |
| accuracy 5–10 / 10–20 / 20–40 steps after the switch | 0.79 / 0.90 / 0.93 |
| segments in which the six variables are never all correctly routed | 34 of 99 |
| latency until all six are correct (median / mean) | 6 / 38 steps |

Planning error compounds across the variables a plan depends on. The figure that matters for an acting agent is
"all variables on the plan's causal chain correctly routed", and it is not reported.

**O2. Identification depends on the window being pure; `identify()` has no change-point or per-example handling.**
I used X3's saved v2 library (seed 0) and 40 visited contexts (`R2-ROUTE_on_X3_window.py`) [EMP-ours].

| window | id-acc per variable | all 6 correct | NMSE median / mean / p90 |
|---|---|---|---|
| X3 protocol (n = 30, pure) | 0.946 | 0.675 | 0.019 / 0.020 / 0.029 |
| single example (n = 1) | 0.863 | 0.400 | 0.029 / 0.219 / 0.607 |
| n = 4 | 0.921 | 0.575 | 0.022 / 0.119 / 0.229 |
| straddling: 25 of 30 transitions from the target context | 0.904 (changed variables 0.714) | 0.500 | 0.021 / 0.190 / 0.628 |
| straddling: 15 of 30 | 0.850 (changed variables **0.482**) | 0.275 | 0.090 / 0.288 / 0.944 |
| straddling: 5 of 30 | 0.771 (changed variables 0.143) | 0.125 | 0.443 / 0.525 / 1.077 |
| interleaved 2-context batch | 0.590 | **0.013** | 0.638 / 0.906 / 2.011 |
| narrow window (states near one point) | 0.900 | 0.550 | 0.025 / 0.253 / 0.655 |
| passive window (a = 0) | 0.946 | 0.675 | 0.019 / 0.021 / 0.030 (**no loss: supports X3**) |
| observation-noise sd 0.1 / 0.3 on the window | 0.942 / 0.550 | 0.650 / 0.000 | 0.020 / 0.936 (median) |

Online, `observe()` does split at the exact change point (rule v2), which is real progress. The evaluation path does
not use it, so the reported past, unseen and planning numbers carry no information about the straddling case.
Per-example (single-transition) inference works for 86% of variable-contexts, with heavy tails. It is never used in
the reported evaluation. Mixed-context batches would need it.

**O3. "Exactly 18 modules on seed 0" hides an incorrect, permanent mechanism reuse.** I mapped the saved seed-0 v2
library through its provenance (`R2-ROUTE_on_X3_window.out` header, `_online.py`):

- Variable 3 has 2 versions.
  - Its true mechanisms v0 and v1 share library version 3:1, split 3400 / 4070 transitions.
  - The two mechanisms differ by an rms of **11 noise standard deviations** (NMSE 0.45 between their means), so they
    are not locally indistinguishable (F5 does not apply).
- Variable 5 has 4 versions, one of them a duplicate of true v0.

The event log shows what happened to variable 3:

- At t = 903, when true v1 first appeared, the rule *switched* to the version holding v0 instead of spawning.
- No merge was involved (the run's only 2 merges are on variable 2).
- From then on, both mechanisms' data were accumulated into one version for the remaining 9100 steps. This is T7
  averaging inside the library. Online routing of variable 3 is capped at 0.65.

Mechanism: switching needs +5 nats over staying, while spawning needs +10 nats over the *best switch*. On a 20–30
transition window a fresh 37-feature model pays a large Occam penalty, so an existing version that fits moderately
wins. This is the mirror image of X3's own "asymmetry under segmentation error" lesson (§6.3). There, the bias was
towards growth; here it is towards **incorrect reuse**, and nothing in the code detects or repairs it.

C-X3-10's parenthetical "(exactly 18 = true count on seed 0)" should be corrected: 18 = 17 correct + 1 duplicate,
with 1 true mechanism never given its own version.

**O4. Claimed reversibility is not implemented.**

- `_absorb` archives the absorbed version's statistics [CODE fml.py:420-432], but no code path ever re-splits a
  merged version.
- The text says "re-split on contradiction" (F5) and "merges reversible" (§1 Q2, §2.4). Both are [HYP], not
  properties of the prototype.
- Incorrect reuse through *switch* (O3) leaves no archive entry at all; only the raw evidence log could undo it.
- Revisions by returning, slightly changed mechanisms (§4.3) are likewise irreversible without the log.

**O5. On regimes that are observationally identical on the window, VFML is confidently wrong. It neither abstains
nor reports the ambiguity.** `R2-ROUTE_on_X3_indist.py`, 3 seeds × 150 windows per version [EMP-ours]:

- **Setup.** Variable 0 has two versions that coincide for s0 ≤ 0.1 and differ by up to 0.9 for s0 > 0.1.
- **Training.** VFML learned them correctly as 2 versions, purity 0.997.
- **Full-range window (X3 protocol).** id-acc 1.00; accumulated evidence η ≈ 300 nats.
- **Window confined to s0 ∈ [−1, 0].** η = 0 exactly, so every learner is at 1/2 (Le Cam; the window laws are
  identical). VFML's id-acc is 0.50, but it is **systematically biased**:
  - A is picked 86% of the time at n = 30, B only 14–21%.
  - At n = 200, B is picked 1% of the time, with a **mean posterior of 0.99 on the wrong version** whenever the
    truth is B.
- **Consequence.** Squared error on the disagreement region (s0 > 0.3) is 0.21 for B, against 3e-4 with a
  full-range window (700×).

The predictive variance cannot flag this, because each version is confident in its own region. More zero-information
data makes the wrong answer *more* certain. Estimation and misspecification error in the version fits (B must fit a
kink that A does not) turns zero true evidence into confident evidence.

This matters for planning:

- CEM drives the state where the objective requires, which is generally off the identification window's support.
- T6 then fails silently, and T3 is vacuous. Both are correct as stated, but neither protects the agent.

The remedy is a version-posterior mixture plus an explicit "ambiguous" state that triggers active identification
(H5). The mixture alone did not help here, because the posterior itself was miscalibrated.

**O6. T4's false-spawn control and the stability of routing are Gaussian-specific.** `R2-ROUTE_on_X3_T4null.py`,
null hypothesis "no change ever" [EMP-ours]:

| world (no mechanism change at any time) | runs | false spawns (total) | T4 bound on the expectation (summed) | switches (no change!) |
|---|---|---|---|---|
| X3 well-specified world, Gaussian noise (control) | 8 | **0** | 5.45 | 0 |
| same, Student-t(3) noise rescaled to sd 0.05 | 8 | **20** (1–3 per run, every run > 0) | 5.45 | 54 |
| same, heteroscedastic noise (sd ∝ 0.3 + 1.4\|s0\|) | 2 | 0 | 1.36 | 0 |
| same, true weight scale 3× the prior's | 2 | 0 | 1.36 | 0 |
| MechWorld (tanh, misspecified), 1 context, 3000 steps | 6 | 12 (0–6 per run) | 4.90 | **192** (0–89 per run) |
| MechWorld, 1 context, 10 000 steps | 1 | 2 | 2.72 | **317** |
| MechWorld noise 0.01 / 0.1 with the tuned prior | 1 / 1 | 2 / 1 | 0.82 / 0.82 | 110 / 1 |

The theorem is not refuted, because its assumption A5 fails in each violating row. It is honestly supported in the
Gaussian, heteroscedastic and prior-scale rows. Two points matter for routing:

- Mild heavy tails break the time-uniform guarantee by about 4×.
- In the misspecified world, the router *switches* 317 times in 10 000 steps of a world that never changes. That is
  routing churn among spurious versions, which no metric in X3 reports. A downstream planner sees its model flip
  with no environmental cause.

**O7. The latent-cause logic scales in the number of versions, but cost scales badly in the number of variables**
(`R2-ROUTE_on_X3_scaling.py`, §4.5).

- **Storage.** Per-version state is nP·(F² + F + 2) floats with nP = Σ_{i≤k} C(J, i) = Θ(J^k). Persistent memory is
  therefore Θ(Σ_j M_j · J^k F²): cubic in J at k = 2, not "Σ_j M_j modules of constant size".
- **Compute.** Active compute per step is Θ(J · J^k F²), plus a change-point test of cost Θ(n (K+2) J^k F³) per
  triggered variable.
- **Measured:**
  - per-step cost rose from 3.3 ms to 116 ms (J = 6 → 24) without changes;
  - with switching it rose from 24 ms to 990 ms (J = 6 → 18), with single steps of 33–59 s at J = 18–24;
  - the code's formula gives 15.9 GiB at J = 100 for 3 versions per variable.
- **Versions.** In M (versions per variable, well-specified world, up to 24) identification held: modules = M, online
  routing 0.96–0.98. One near-duplicate mechanism was absorbed at M = 24.

**O8. The noise prior is quasi-privileged.** a0 = 20 and b0 = 0.05 (≈ 40 pseudo-observations of σ ≈ 0.05) were
chosen on dev seed 100 of the same generator, because a weak prior fragmented the library to 36 modules for 17
mechanisms [EMP-X3 dev record]. X3 calls it a "misspecification patch". It is a known noise scale.

In my null runs, noise 0.01 and 0.1 with the tuned prior produced 1–2 false spawns, and 110 switches at 0.01. This
is moderate robustness [EMP-ours, 1 seed each]. It should be reported as a sensitivity curve, not hidden in the
appendix.

---------------------------------------------------------------------------------------------------------------

## 4. Counterexamples

### 4.1 Mathematical: no identification guarantee without distinguishing evidence

Let the window law be P_A^W = P_B^W (versions coincide on the window's support). For any identification rule ψ and
prior ½/½, P(ψ wrong) ≥ ½ (1 − TV(P_A^W, P_B^W)) = ½. Any downstream prediction on inputs where f_A ≠ f_B then has
expected squared error ≥ ¼ ‖f_A − f_B‖² under the MMSE mixture, and ≥ ½ ‖f_A − f_B‖² under any MAP choice.

T3 is consistent with this, because its event requires η > 0. The proposal's summary sentence ("identification error
falls exponentially in the evidence an identification window carries") is true. But the agent does not choose its
evidence in the reported protocol, and planning queries leave the window's support.

**Executable:** `R2-ROUTE_on_X3_indist.py` (§3 O5). It also shows that VFML's posterior violates the
½ calibration that exact Bayes would give under a correct model: 0.99 on the wrong version.

### 4.2 Pure-window assumption

`R2-ROUTE_on_X3_window.py` (§3 O2): straddling and interleaved windows, single-example inference, and narrow and
noisy windows, all on X3's own saved library.

### 4.3 Change-and-return with noise (well-specified world; supports X3, with two caveats)

`R2-ROUTE_on_X3_return.py`, J = 3, matched prior, 2 seeds per condition, segments A, B, C, A*, B, A of 600 steps
[EMP-ours]:

| return condition | what VFML did with A* | modules (var 0) | online routing acc. per segment | recovery latency (steps) | NMSE of original A: before A* → end |
|---|---|---|---|---|---|
| exact (A* = A) | switched back to A (re-activation) | 3 | ≥ 0.97 | 0–3 | 3e-4 → 1e-4 (improves) |
| A* = A + 5% of the A–B distance | **absorbed into A** (revision) | 3 | A* never separated; other segments ≥ 0.99 | other switches 0–6 | 3.6e-4 → 1.5e-3 and 1.8e-4 → 5.8e-4 (**3–4× worse, permanently**) |
| A* = A + 15% | new version after 6–18 steps | 4 | ≥ 0.97 | 0–18 | unchanged |
| A* = A + 40% | new version immediately | 4 | ≥ 0.99 | 0–3 | unchanged |
| A returns, sensor noise ×2 | absorbed into A | 3 | — | 0–3 | unchanged (mean unaffected) |
| A returns, sensor noise ×4 | **new version "A-noisy"** (+1 transient spawn and merge in seed 1) | 4 | ≥ 0.975 | 0–15 | unchanged |

(The first segment's accuracy, 0.968, is the 20-step start-up window. Latencies are for the switches after it.)

This is honest support: in the well-specified world, recurrence is detected, re-used, and online routing recovers
within about 3–18 steps without labels.

Caveats:

1. **Below the τ thresholds, a changed return is a silent, irreversible revision of the old version.** A is no
   longer "untouched" (T2 no longer applies), and nothing records that A was revised by a different regime.
2. **A change of noise level alone allocates a mechanism version** (F8 confirmed). Growth then tracks sensor
   regimes, not mechanisms.

### 4.4 T4 outside its null

`R2-ROUTE_on_X3_T4null.py` (§3 O6).

### 4.5 Scaling in J and M

`R2-ROUTE_on_X3_scaling.py` (+ `_part1a.out` for the first pass) [EMP-ours]. Setup:
- CPU 48, 1 thread, i.i.d. inputs from the well-specified world, X3 defaults (all |P| ≤ 2 parent sets, F = 37).
- "switch" = every variable alternates between 2 versions every 60 steps.

**Part 1, number of variables J:**

| J | nP | floats per version | ms/step, no change | ms/step, switch regime | worst single step (switch) | peak RSS |
|---|---|---|---|---|---|---|
| 6 | 21 | 29.6 k | 3.3 | 24 | 0.8 s | 0.32 GB |
| 12 | 78 | 110 k | 20 | 173 | 5.7 s | 0.50 GB |
| 18 | 171 | 241 k | 52 | 990 | 33 s | 0.84 GB |
| 24 | 300 | 422 k | 116 | 1 444 (100 steps) | 59 s | 0.96 GB |

Fitted slopes from J = 6 to 24:

- per-step cost about J^2.6 without changes (J = 6 → 24);
- during switching, about J^3.4 (J = 6 → 18). The 100-step J = 24 run contains proportionally fewer switches, so its
  mean underestimates;
- per-version storage exactly Θ(J²) at k = 2.

The code's own formula gives the following, for 3 versions per variable:

| J | per version | all versions |
|---|---|---|
| 50 | 14 MiB | 2.0 GiB |
| 100 | 54 MiB | 15.9 GiB |
| 200 | 216 MiB | 126.5 GiB |

Per-variable latent-cause inference factorises in its *logic*. Its cost does not, because every variable enumerates
parent sets over all J variables. A CAM-scale state (hundreds of typed fields) needs sparse parent-candidate
selection, which loses exact BMA (X3 F7 says so).

**Part 2, number of versions M per variable (J = 2, 6M segments; honest support for X3):**

| family | M | modules | true mechanisms without own version | purity | online routing acc. | spawns / merges |
|---|---|---|---|---|---|---|
| far | 3 / 6 / 12 / 24 | 3 / 6 / 12 / 24 | 0 / 0 / 0 / 0 | ≥ 0.999 | 0.98 / 0.98 / 0.98 / 0.98 | 3/0, 21/15, 50/38, 114/90 |
| near | 3 / 6 / 12 / 24 | 3 / 6 / 12 / 23 | 0 / 0 / 0 / **1** | ≥ 0.997 | 0.95 / 0.96 / 0.96 / 0.96 | 3/0, 7/1, 30/18, 59/36 |

In the well-specified world, the per-variable inference scales in M:

- module count stays equal to M up to 24 versions;
- online routing stays about 0.96–0.98;
- the top-3 candidate preselection did not lose the true version.

Two costs appear:

- **Transient duplicates.** Up to 114 spawns and 90 merges for 24 mechanisms. During the 150-step merge interval,
  duplicates exist and split the evidence.
- **One absorbed mechanism at M = 24 (near family).** The same failure type as O3, rarer when the model is
  well-specified.

---------------------------------------------------------------------------------------------------------------

## 5. The 17 questions (DIRECTIVE Part 5 §10)

1. **What exactly is preserved?** The sufficient statistics (G, h, yy, n) of every version that receives no commit
   or merge. Its predictor is then bit-identical (T2; fresh-process check 0.0 [EMP-X3]). Not preserved:
   - a version that keeps receiving data, including data of a *different* but sub-threshold mechanism (§4.3) or of a
     wrongly reused one (O3);
   - the identification/routing outcome for an old context, which depends on every later version that competes in
     `identify()`.
2. **What may change?** New versions may be added. Active versions are revised by every commit routed to them.
   Merges sum versions irreversibly in the prototype (O4). The routing decision for any context may change.
3. **Mathematical guarantees.**
   - T1 (per version, given the assignment).
   - T2 (an untouched version is invariant).
   - T3 (joint bound with the evidence event; needs predictives = truth and a single-version window).
   - T4 (Bayesian well-specified null only).
   - T5b (lower bound).
   - T6 (uniform ε on visited pairs).
   - T7.
4. **Numerical approximations.**
   - T1 holds to summation error (3e-15).
   - Every identification and growth statement under misspecification is empirical.
   - The noise prior is a tuned patch (O8).
   - Bit-identity needs a fixed BLAS and thread configuration.
5. **Privileged routing.**
   - Online: none (task ids, boundaries, mechanism ids and context codes are all absent).
   - Evaluation: oracle segmentation and coverage in every past, unseen and planning number (§2).
   - Structural: a given variable factorisation, a correct in-degree bound and a tuned noise prior.
6. **Unseen examples.** Inside a version: random-feature ridge generalisation. Unseen *combinations*: excellent when
   identification is right (0.028 vs 0.025 [EMP-X3], oracle-segmented). Off the window's support: no guarantee, and
   it is confidently wrong when versions coincide on the window (O5).
7. **Contradictory evidence.** Handled by versioning when the contradiction exceeds τ_switch / τ_new on a window.
   Below threshold it is averaged into the active version (§4.3). At a new mechanism's first appearance it can be
   absorbed into an existing version by a switch, with permanent averaging (O3: 11-σ contradictions averaged for
   9100 steps).
8. **Change and return.**
   - Well-specified world: re-activation without labels in 0–18 steps (§4.3) [EMP-ours].
   - MechWorld seed 0: online accuracy 0.44 in the first 5 steps after a switch, 0.90 after 10–20 steps (O1).
   - A noisier or slightly changed return is either absorbed (revising the old version) or spawned (growth).
9. **Saturation.** No capacity saturation (append-only), but growth instead:
   - storage is Θ(J^k F²) per version;
   - routing cost grows linearly in the number of versions (candidate ranking);
   - in the well-specified world the top-3 preselection did not lose the true version up to 24 versions (§4.5, part 2),
     but transient duplicates rose to 114 spawns and 90 merges.
10. **Noisy observations.** Dynamics noise is the model's noise. There is no errors-in-variables model:
    - window observation noise of 0.3 collapses identification (0.55 per variable, 0/40 contexts with all six right);
    - heavy-tailed noise breaks T4 by about 4× (O6).
11. **1,000–10,000 shifts.** Not run by X3 (100 shifts). Extrapolation from the online run:
    - each shift costs about 6–38 steps of partially wrong routing (O1);
    - misspecification adds roughly 0.1 modules per shift in 2 of 3 seeds [EMP-X3];
    - churn: hundreds of spurious switches per 10 000 steps even without shifts (O6).

    Untested; I predict linear module growth under misspecification at a slope of about 0.05–0.1 per shift [HYP].
12. **Shared representation must change.** Impossible in place (the feature bank is immutable). A new feature block
    or parent set is a new hypothesis that starts empty unless the raw log is kept (F13, H2 = [HYP]).
13. **Real persistent memory.**
    - Σ_j M_j × nP × (F² + F + 2) floats, with nP = Θ(J^k), plus the archive.
    - Seed 0: 0.53–0.85 M floats [EMP-X3]. At J = 100 and k = 2: 7.1 M floats (57 MiB) per version.
    - Exact backfill or reversal needs the raw evidence log, which grows linearly in time.
14. **Active computation.**
    - Θ(J·nP·F²) per step (features, gate, commits).
    - Θ((K+1)·nP·F³) per test.
    - Change-point decision: Θ(n·(K+2)·nP·F³) per triggered variable, with memory n·nP·F² floats (§4.5).
    - Planning: H·pop·iters·J·nP·F per decision.
15. **Beats simple replay?** Yes, on its toy and under oracle-segmented identification (past NMSE 0.025 vs 0.188
    for MLP+replay). The replay MLP is context-blind, though. A history-conditioned replay model was not compared;
    that comparison is the decisive one (§6).
16. **Novel combinations?** Yes, per variable, given correct per-variable identification. This is the genuine
    strength (T3 independent of joint novelty; 0.028 vs TML 0.297). Under a straddling or mixed window it falls with
    identification (O2).
17. **Truly learns neural parameters?** It learns the readout parameters of random-feature networks in closed form;
    hidden features are frozen and random. It learns a library of linear models over fixed nonlinear features, not
    representations.

---------------------------------------------------------------------------------------------------------------

## 6. Most decisive discriminating experiment (pre-registrable)

**E-ROUTE-X3: end-to-end routed world model on MechWorld and a 1,000-shift variant, with no evaluator windows.**

- **Protocol.**
  - Stream as in X3 E1, with 1,000 shifts of 50 steps each (3 seeds), plus a "hard-identification" arm: 30% of
    version pairs coincide on half the state space (as in `_indist`).
  - Every prediction, retention and planning query is answered using **only the learner's own online history**
    (the last ≤ 30 transitions it actually experienced, which may straddle changes or come from another context).
  - Probes are queried at random times, including 1–10 steps after a switch.
  - Planning episodes start mid-segment and include a context switch with probability 0.3.
- **Arms.**
  - VFML: its own online active assignment, and alternatively change-point-aware identification over its history.
  - Oracle-context VFML (true version ids): the upper bound.
  - Analytic random-feature ridge on (s, a) and on (s, a, summary of the last k residuals).
  - MLP + reservoir replay, also with a history encoder (last k transitions as input).
  - TML.
  - The other proposals' routed variants where they can run (H3's kns router; H2 with its address rule).
- **Metrics.**
  - Online all-variable routing accuracy vs steps since a switch.
  - NMSE at random times; NMSE in the first 10 steps after a switch.
  - Planning score with a mid-episode switch.
  - Calibration (ECE) of the version posterior.
  - Abstention rate on the hard-identification arm.
  - Modules after 1,000 shifts.
- **Pre-registered success criterion for VFML.**
  - Median NMSE at random times ≤ 1.5× its oracle-context NMSE.
  - All-variable routing ≥ 0.9 from 10 steps after a switch.
  - Planning ≥ 0.8 of oracle with a mid-episode switch.
  - Modules ≤ 1.5 × Σ_j M_j at 1,000 shifts.
  - Version-posterior ECE ≤ 0.1 on the hard arm.
  - Each criterion must hold while beating the history-conditioned MLP+replay by ≥ 2× in median NMSE.
- **Refuted if:** the history-conditioned MLP+replay reaches VFML's NMSE within 1.5×, or VFML's all-variable
  routing is < 0.8 at 10–20 steps after a switch.

---------------------------------------------------------------------------------------------------------------

## 7. What is genuinely complementary / worth adopting

- **Per-variable (factored) latent causes.** Identification complexity scales with Σ_j M_j and is independent of
  whether the joint combination was seen. This is the only routing design among the six that composes. Adopt it for
  any mechanism-level router (Component D).
- **Exact change-point decision rule v2.** The finding that a coarse segmentation grid biases expansion is a real,
  transferable lesson (C-X3-12). My O3 adds its mirror image: the τ asymmetry biases towards reuse.
- **Separation of online routing (active version) from evaluation identification.** It makes end-to-end vs
  oracle-segmented reporting easy. The reconstruction in O1 cost zero compute because the event log is complete:
  keep complete event logs.
- **To add:**
  - version-posterior mixtures plus an explicit ambiguity state that triggers active identification (H5);
  - a re-split test for versions whose residuals become bimodal (fixes O3 and O4);
  - a heavy-tailed (Student-t) likelihood for the spawn test, so that T4 holds beyond Gaussian noise;
  - per-example routing for mixed batches.

---------------------------------------------------------------------------------------------------------------

## 8. Proposed KB entries

See `reviews/R2/R2-ROUTE_KB_ENTRIES.md` (ids C-R2ROUTE-1…, Q-R2ROUTE-1…, D-R2ROUTE-1…). The X3-related lines are
C-R2ROUTE-1 to 7, Q-R2ROUTE-1 to 3 and D-R2ROUTE-1 to 2.
