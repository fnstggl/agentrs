# P3 Acceptance reconciliation

Written: 2026-12-11 by Phase III Team J.
Source of truth: `LEDGER.md` (append-only), round-2 log files in `results/p2_dev/acceptance/round2/logs/`, and
`report/ARCHITECTURE_V2.md` §9 (thresholds, pre-registered before any run).

Verdict codes: **PASS** / **FAIL** / **INCOMPLETE** / **PENDING** / **NOT RUN**.
Thresholds are taken verbatim from ARCHITECTURE_V2 §9. They are not revised retroactively.

---

## Criterion A — Autonomous knowledge acquisition

**Threshold (ARCHITECTURE_V2 §9):** ≥1 entry of each kind; every entry with learner provenance (git author = learner,
evidence refs resolve to logged transitions or feedback); no human-authored content; ablation on a probe set drawn
from the dev stream shows the entries carry information (with−without > 0, CI excludes 0).

| phase | run | verdict | key numbers |
|---|---|---|---|
| Phase I (round 1) | p2acc_live_A_20261209 (40 AB dev tasks) | **FAIL** | kinds complete (fact 53, rule 20, question 46, example 17, mechanism 2, episode 40); provenance 1.0; evidence_resolves 1.0; predictive ablation 0 (CI [0,0]); only 4 WM hypotheses; stream score 0.485→0.474 |
| Phase II (round 2) | AR2_20261210 (40 AB dev tasks, R2.0 protocol) | **FAIL** | "mechanism" kind absent; "skill" kind blocked; provenance 1.0; evidence_resolves 1.0; prequential ablation logged in B.log — criterion not met independently of B |
| Phase II supplement | A task ablation (pre-registered, 35 dev tasks × 3 reps) | **CONFIRMED** (separate analysis) | learned − fresh score +0.1748 CI95 [+0.0813, +0.2736]; success +0.152 [+0.038, +0.286]; this is a task-score ablation, not the A criterion's predictive ablation, so A's FAIL verdict stands |

**To pass:** a live run with all required kinds including "mechanism"; the predictive ablation CI must exclude 0.
The A task ablation result is encouraging but does not satisfy the A criterion's pre-registered ablation rule.

---

## Criterion B — Predictive world modeling

**Threshold:** accuracy and log-loss beat (i) a frequency baseline and (ii) the executor LLM prompted without the
WM, at equal context; calibration reported; ≥1 counterfactual query answered on an unseen state and checked.

| phase | run | verdict | key numbers |
|---|---|---|---|
| Phase I (wave 3) | p2dev_wm_llmbase ($0.137; SLB dev + toy) | **not met** | WM beats frequency on banking log-loss (+0.14 nats); WM beats LLM on banking, ties retail; LLM more accurate than WM on toy (+0.083 [+0.017, +0.15]); no live AB-dev run |
| Phase II (round 2) | BR2_20261210 (40 AB dev tasks) | **FAIL** | prequential accuracy 95.75% (frequency baseline 91.91%), n=1484; raw WM logged_pre_action accuracy 90.97%; calibration logged; criterion formally not met per B.log verdict |

**Detail from B.log:**
- prequential wm_accuracy 95.75%, frequency_accuracy 91.91% (WM beats frequency: part (i) met)
- LLM-without-WM baseline comparison: not definitively resolved in round 2 (B.log verdict = fail)
- Calibration: 0.4–0.9 bins logged; highest bin (0.9–1.0, n=1251) accuracy 98.9%

**To pass:** a live AB-dev run where the WM prequential accuracy beats both the frequency baseline and the LLM
executor prompted without the WM, with calibration reported and ≥1 verified counterfactual query.

---

## Criterion C — Executable skill acquisition

**Threshold:** ≥3 admitted skills with learner provenance; each applied to ≥3 unseen instances with success checked
by the benchmark's evaluator or independent state check; success ≥ LLM-only rate on those instances, or equal
success at lower LLM cost.

| phase | run | verdict | key numbers |
|---|---|---|---|
| Phase I AB pilot | ab_pilot_swm_s0 | **FAIL** | 6 skills stored with gate OFF (P2 audit: not a valid result); 0 validated |
| Phase II skills reviews (1–4) | mechanics (fake LLMs, no paid run) | **FAIL (mechanics)** | toy C: 2 of 3 required skills reached execute; toy success 0.27 with skills vs 0.55 without (unexplained) |
| Phase II item-A resynth | p2dev_skills_resynth_s0 (pre-registered) | **NOT MET** | 9 admitted_L1 (advise), **0 at L2**; criterion (≥3 L2) not met; cause: 8 of 9 have no bindable other instance |
| Phase II practice pilot | 20261210r (10 tasks) | partial evidence | 1 L2 skill admitted (s-mark-gmail-message-read-v2); not a criterion run; demonstrates the admission ladder works at scale |

**To pass:** ≥3 L2 admitted skills from production runs with hash-chained provenance, each validated on ≥3 unseen
instances. The practice full build (100 tasks, pending) is the next candidate.

---

## Criterion D — Skill composition

**Threshold:** ≥1 admitted skill that calls ≥1 other admitted skill, re-validated, used successfully on an unseen
instance.

| phase | run | verdict | key numbers |
|---|---|---|---|
| Phase II toy | mechanics (fake LLMs) | **FAIL (mechanics)** | composite admitted, then suspended when a component went suspect |
| Phase II live | — | **NOT RUN** | blocked on C |

**To pass:** C must pass first; then a composition run with the described re-validation.

---

## Criterion E — In-task learning

**Threshold:** trace shows surprise → hypothesis → changed later action in the same task; on-vs-off success
difference > 0 with paired CI, or the per-task mechanism instances counted and inspected.

| phase | run | verdict | key numbers |
|---|---|---|---|
| Phase I (round 1) | p2acc_live_E_20261209 (30+30 AB dev, resumed) | **PASS (mechanism)** | 25 chains in 17/30 ON eps; ON−OFF score −0.071 [−0.218, +0.079]; no benefit shown, mechanism demonstrated |
| Phase II (round 2) | ER2_20261210 (30 tasks × 3 reps, PRE-REGISTERED) | **PASS** | ON−OFF cluster CI95 lower bound −0.097 > −0.10 (margin); score_on 0.649 vs score_off 0.6777; pairs 90 |

**E.log (verbatim cluster):** `{"ci95": [-0.0287, -0.0968, 0.0379], "tasks": 30, "reps_per_task": [3]}`
Lower bound −0.0968 > −0.10: threshold met.

**Status:** PASS on mechanism threshold. No benefit (improvement in score) demonstrated; the criterion requires
mechanism or benefit, and mechanism is documented. Round-2 verdict confirmed.

---

## Criterion F — Knowledge revision

**Threshold:** contradicted entry is revised (new version, old kept, link "supersedes"); post-drift predictive
accuracy recovers within M tasks; skills touching the drifted action are re-validated.

| phase | run | verdict | key numbers |
|---|---|---|---|
| Phase I toy | fake LLMs | **FAIL (toy)** | 0 supersessions (re-checked after counter bug fix; finding stands) |
| Phase II live | — | **NOT RUN** | SLB drift run pre-registered but not started; no AB drift run |

**To pass:** a live run on a stream with a confirmed policy drift; the repository must show a versioned supersession
linked entry.

---

## Criterion G — Knowledge compression

**Threshold:** size (entries and tokens) falls ≥30% while predictive accuracy and probe-set score stay within
equivalence margin (lower bound > −0.10); every removed item recoverable from git.

**G-R2 revision (ARCHITECTURE_V2 §9.2):** round-2 primary is system-level (deployed write policy + L3) vs a
raw-accumulation counterfactual of the A-R2 stream. Size ≥30% smaller in both entries and tokens; probe S[52:87] × 3;
equivalence margin lower bound > −0.10; recoverability from git.

| phase | run | verdict | key numbers |
|---|---|---|---|
| Phase I toy | fake LLMs | pass (mechanics) | −52% entries, −65% tokens; every removed item recoverable |
| Phase II (round 2) | GR2_20261210 | **INCOMPLETE** | interrupted at 53/105 probes, $0.4429 of $1.45 cap; partial archived at round2/G_interrupted_20261210/; full restart needed with --date 20261210 |

**To pass:** G-R2 must complete. If the restart also fails, G is reported incomplete.

---

## Criterion H — Scalable retrieval

**Threshold:** repository ≥2,000 entries incl. distractors; briefing ≤B tokens; recall@k of gold-relevant entries
≥0.8; task score with large repository not worse than small (equivalence margin).

| phase | run | verdict | key numbers |
|---|---|---|---|
| Phase I (round 1) | p2acc_live_H_20261210 (2,919 entries) | **FAIL** | recall 0.743 < 0.8; briefing ≤1,500 tokens (cap met); large−small score +0.112 [−0.046, +0.303]; miss cause diagnosed: global BM25 (fixed scope-local 01:18 2026-12-10) |
| Phase II (round 2) | H2-learn + H2-label | learn and label complete (rc 0); gold sha256 fe5a64ed…df4 committed | **H2-measure PENDING** |

**What remains:** H2-measure must run (off-peak, cap $2.51, --date 20261210) after G-R2 completes or is marked done.
The scope-local BM25 fix was applied before the round-2 H2 build, so recall is expected to improve, but the verdict
is PENDING until the measure run completes.

---

## Criterion I — Persistence

**Threshold:** kill the process mid-stream, restart from disk; identical briefing, predictions and skill set after
restart (byte-level digests); stream continues with no loss.

| phase | run | verdict | key numbers |
|---|---|---|---|
| Phase I toy | fake LLMs; unplanned live restart during E | pass (mechanics) + supplementary live | digests equal after reload; resume extended checkpoint |
| Phase I planned live | p2acc_live_H (killed and resumed) | supplementary (incomplete digests: killed process did not record) | — |
| Phase II (round 2) | IR2_20261210 (marketing M[0:10], PRE-REGISTERED) | **PASS** | SIGKILL inside ep0005's L2 session; 7/7 digests equal at restart; stream completed 10/10; 2/39 write refusals; $0.1011 |

**I.log:** `{"killed_rc": -9, "resumed_rc": 0, ...}` (10 marketing tasks listed)

**Status:** PASS. Round-2 live evidence is clean.

---

## Criterion J — Integrated loop

**Threshold:** one dev run with all levels enabled; every mechanism A–I fires at least once; each event resolves to
code paths and commits; run report lists them.

| phase | run | verdict | key numbers |
|---|---|---|---|
| Phase II toy | fake LLMs, mechanics only | **FAIL** | D did not fire; toy success 0.27 with skills vs 0.55 without (unexplained degradation) |
| Phase II live | — | **NOT RUN** | blocked on C, D, G, H |

**To pass:** C and D must pass; G and H must pass; then a single integrated run where all eight mechanisms fire and
are traced to code paths.

---

## Summary table (as of 2026-12-11 00:32 UTC)

| Criterion | Phase I verdict | Phase II round-1 | Phase II round-2 | Current status | What is needed |
|---|---|---|---|---|---|
| A | FAIL | FAIL | FAIL | **FAIL** | "mechanism" kind; predictive ablation CI excludes 0 |
| B | not met | not met | FAIL | **FAIL** | LLM-without-WM baseline beaten live on AB-dev |
| C | FAIL | FAIL (mechanics) | NOT RUN | **FAIL** | ≥3 L2 admitted skills; practice build needed |
| D | — | FAIL (mechanics) | NOT RUN | **FAIL** | C must pass first |
| E | — | PASS (mechanism) | PASS | **PASS** | — |
| F | FAIL (toy) | — | NOT RUN | **FAIL** | live drift stream needed |
| G | pass (mechanics) | — | INCOMPLETE | **INCOMPLETE** | G-R2 full restart needed |
| H | — | FAIL | PENDING (H2-measure) | **PENDING** | H2-measure run needed |
| I | pass (mech)+supp | — | PASS | **PASS** | — |
| J | — | FAIL | NOT RUN | **FAIL** | C, D, G, H must pass first |

**Passes confirmed:** E, I
**Fails confirmed:** A, B, C, D, F, J
**Incomplete / pending:** G, H

No threshold has been retroactively lowered. All FAIL verdicts are recorded exactly as found.
