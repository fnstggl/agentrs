# Experiments registry (Phase I + Phase II)

All runs are listed, including failed and aborted ones. This file supersedes `EXPERIMENTS.md` and adds Phase II.
Status: smoke | pilot | controlled | failed | aborted | incomplete.
Results live in `results/<run_id>/` or `results/p2_dev/<run_id>/`.

---

## Phase I — ServeLearnBench and AutomationBench (2026-12-09)

| run_id | benchmark | condition | models (learn→exec) | tasks (learn/test) | seeds | cost $ | status | headline |
|---|---|---|---|---|---|---|---|---|
| smoke-llm-client | — | client connectivity | ds-flash, glm-flash | — | — | <0.001 | smoke | both providers answer; DS thinking can be disabled |
| smoke-toy | toy order desk | full SWM | ds-flash→ds-flash | 6/0 | 1 | 0.013 | smoke | loop runs end-to-end; learner bug fixed |
| ab_smoke_swm | AutomationBench (split seed 0) | full SWM (map+rules+skills) | ds-flash→ds-flash | 2/2 | 1 | 0.238 | smoke | pipeline runs; test 0/2→1/2; **gate was OFF** (P2 audit) |
| slb_pilot_b1w0_swm | SLB banking_l1 W0 only (TRUNCATED) | SWM | ds-flash→ds-flash | 36/20 | 1 | 0.103 | pilot | H 70.0; pipeline check only |
| slb_pilot_b1w0_notesc | same, truncated | consolidated notes | ds-flash→ds-flash | 24/20 | 1 | 0.069 | pilot | H 0.0; pipeline check only |
| slb_check_runner_ds / _glm | banking_l1 W0, 2 test | Blind | ds-flash / glm-flash | 0/2 | 1 | 0.003/0.001 | smoke | runner + meter work |
| slb_b1_g_blind_s0 | SLB banking_l1 full | Blind (official) | —→glm-flash | 0/178 | 1 | 0.109 | controlled | H 0.0 / F 93.6 (paper 0.0/95.7: reproduces) |
| slb_b1_g_oracle_s0 | SLB banking_l1 full | Oracle (official) | —→glm-flash | 0/178 | 1 | 0.057 | controlled | H 100 / F 100 (paper 100/100: reproduces) |
| exam_banking_l1 (none, oracle) | exam 240q | no memory / oracle | glm-flash | — | 1 | 0.009 | smoke | none adapt 0.0 / oracle 100: exam validated |
| slb_b1_g_swm_glm_s0 | SLB banking_l1 full (336/178) | SWM | glm-flash→glm-flash | 336/178 | 0 | 0.268 | controlled | H 95.2 / F 98.9; per-window H 75/100/100/100 |
| slb_b1_g_swm_glm_s1 | same | SWM | glm-flash→glm-flash | 336/178 | 1 | 0.357 | controlled | H 95.2 / F 97.9; W2 dip = false change claim |
| slb_b1_g_notesc_glm_s0 | same | consolidated notes | glm-flash→glm-flash | 336/178 | 0 | 0.371 | controlled | H 95.2 / F 98.9; at ceiling with SWM |
| slb_chain_b1r1_swm_glm_s0 | retention chain banking_l1→retail_l1→re-test | SWM (domain-scoped) | glm-flash→glm-flash | p1 full; p2 stopped | 0 | 0.533 | aborted (budget) | p1 complete H 100 / F 98.9; retention not measured |
| slb_chain_b1r1_notes_consolidated_scoped_glm_s0 | same chain | consolidated notes (scoped) | glm-flash→glm-flash | p1 full; p2 stopped | 0 | 0.648 | aborted (budget) | p1 H 95.2 / F 92.6; retention not measured |
| exam_banking_l1 (GLM memories) | exam 240q | GLM-built SWM × 2 + notes × 1 | glm-flash | — | — | 0.034 | controlled | adapt 90.0/91.7/87.5; general 97.5/99.2/100 |
| exam_banking_l2 (none, oracle) | exam 300q held-out | no memory / oracle | glm-flash | — | — | 0.025 | smoke | none adapt 0.0/oracle 100: exam validated |
| slb_b1_g_rag_s0 | SLB banking_l1 full | RAG (official) | —→glm-flash | 336/178 | 1 | 1.530 | controlled | H 65.5 / F 95.7 (paper 69.0/95.7) |
| slb_b1_blind_s0 | SLB banking_l1 full | Blind | —→ds-flash | 0/178 | 1 | 0.172 | controlled | H 0.0 / F 95.7 |
| slb_b1_oracle_s0 | same | Oracle | —→ds-flash | 0/178 | 1 | 0.064 | controlled | H 100 / F 100 |
| slb_b1_swm_s0 | same (336/178) | SWM | ds-flash→ds-flash | 336/178 | 0 | 0.365 | controlled | H 97.6 / F 96.8 |
| slb_b1_swm_s1 | same | SWM | ds-flash→ds-flash | 336/178 | 1 | 0.391 | controlled | H 84.5 / F 96.8 |
| slb_b1_notesc_s0 | same | consolidated notes | ds-flash→ds-flash | 336/178 | 0 | 0.551 | controlled | H 46.4 / F 91.5 **CONFOUNDED** (learner budget exhaustion) |
| slb_b1_notesc_s1 | same | consolidated notes | ds-flash→ds-flash | 336/178 | 1 | 0.567 | controlled | H 51.2 / F 95.7 **CONFOUNDED**; paired H +42.3 [31.0, 53.0] void |
| slb_b1_tx_gswm0_to_ds / _gswm1_to_ds / _gnotesc0_to_ds | banking_l1 test only | transplant GLM-built → DS | (glm)→ds-flash | 0/178 | 3 sources | 0.213 total | controlled | all H 95.2 / F 98.9; DS notes deficit is a builder effect |
| slb_b2_blind_s0 | SLB banking_l2 HELD OUT (500/387) | Blind | —→ds-flash | 0/387 | 1 | 0.588 | controlled | H 23.1 / F 90.5 (paper 19.4/82.1) |
| slb_b2_oracle_s0 | same | Oracle | —→ds-flash | 0/387 | 1 | 0.216 | controlled | H 100 / F 100 |
| slb_b2_g_swm_glm_s0 | banking_l2 full | SWM | glm-flash→glm-flash | stopped W2 | 0 | 0.830 | truncated | W0 H 54.3 / W1 48.6; resume cap bug |
| slb_b2_g_notesc_glm_s0 | same | consolidated notes | glm-flash→glm-flash | stopped W3 | 0 | 0.849 | truncated | W0 H 40.0 / W1 62.2; no claim |
| exam_banking_l1 (DS memories) | exam 240q | DS-built SWM × 2 + notes × 2 | glm-flash | — | — | 0.048 | controlled | adapt 94.2/76.7/43.3/25.0; **CONFOUNDED** |
| slb_b2_swm_s0 / _s1 | banking_l2 HELD OUT | SWM | ds-flash→ds-flash | 500/387 | 0,1 | 0.882/0.890 | controlled | H 32.3/36.6, F 79.1/72.6 **CONFOUNDED** (budget exhaustion) |
| slb_b2_notesc_s0 / _s1 | same | consolidated notes | ds-flash→ds-flash | 500/387 | 0,1 | 0.975/0.926 | controlled | H 34.9/28.0, F 88.6/90.0 **CONFOUNDED**; primary H +3.0 [−4.8, 11.0] void |
| exam_banking_l2 (DS memories) | exam 300q held-out | DS-built SWM × 2 + notes × 2 | glm-flash | — | — | 0.073 | controlled | adapt 28.7/52.0/64.7/64.0 **CONFOUNDED**; examinee budget exhaustion |
| exam_banking_l2 (equal-budget memories) | exam 300q held-out; PRE-REGISTERED | SWM × 3 + notes × 3 memories, 32k budget | glm-flash | — | — | 0.160 | controlled | adapt SWM 66.7/79.3/70.7, notes 64.7/82.7/68.7; **F11 fails: +0.2 [−12.2, 12.0]** |
| slb_b2_swmv2_s0 / _s1 | banking_l2 HELD OUT (post-hoc) | swm_v2 (change-claim verification) | ds-flash→ds-flash | 500/387 | 0,1 | 1.266/1.409 | controlled | H 58.6/70.4; vs SWM +30.1 [22.3, 38.2] **CONFOUNDED** (exploratory) |
| slb_b1_swm_pro_s0 | banking_l1 (336/178) | SWM, DS-Pro builder | ds-pro→ds-flash | 336/178 | 0 | 1.131 | controlled | H 78.6 / F 87.2; below DS-Flash-built SWM |
| slb_chain_b1r1_swm_ds_s0 | retention chain banking_l1→retail_l1→re-test | SWM (domain-scoped) | ds-flash→ds-flash | full + retail W0–1 | 0 | 1.472 | controlled | banking W3 100→re-test 100 (no forgetting); retail W0 63.6/W1 76.6 |
| slb_chain_b1r1_notesc_ds_s0 | same chain | consolidated notes (unscoped) | ds-flash→ds-flash | same | 0 | 1.625 | controlled | banking W3 89.6→re-test 89.6 (no forgetting) **CONFOUNDED** (57% no-update) |
| ab_pilot_swm_s0 | AutomationBench (split seed 0) | full SWM (map+rules+skills) | ds-flash→ds-flash | 12/12 | 1 | 1.22 | pilot | 3/12→5/12; **0 skills admitted** (gate was OFF: P2 audit corrects to 6 ungated, unvalidated) |
| slb_pilot_b2w0_eq32k_swm / _notes_consolidated | banking_l2 W0 only (20 test) | SWM/notes, 32k budget | ds-flash→ds-flash | 100/20 | 1 | 0.215/0.234 | pilot | 0/9 no-update blocks; learner cost check only |
| slb_b2eq_swm_s0 / _s1 | banking_l2 HELD OUT; PRE-REGISTERED equal-budget | SWM, 32k | ds-flash→ds-flash | 500/387 | 0,1 | 0.901/1.000 | controlled | H 83.3/77.4, F 99.0/100; 2+2 primary **H −4.3 [−10.2, 1.6]: no difference** |
| slb_b2eq_notesc_s0 / _s1 | same | notes, 32k | ds-flash→ds-flash | 500/387 | 0,1 | 1.446/1.176 | controlled | H 79.0/90.3, F 99.5/96.0 |
| slb_b2eq_swm_s2 | same; robustness check | SWM, 32k | ds-flash→ds-flash | 500/387 | 2 | 0.991 | controlled | H 75.3, F 98.0; 3+3 H −3.4 [−9.1, 2.3]: no difference |
| slb_b2eq_notesc_s2 | same | notes, 32k | ds-flash→ds-flash | 500/387 | 2 | 1.158 | controlled | H 76.9, F 99.0 |
| slb_b1eq_swm_s0 / _s1 | banking_l1 (dev); PRE-REGISTERED equal-budget | SWM, 32k | ds-flash→ds-flash | 336/178 | 0,1 | 0.375/0.318 | controlled | H 85.7/100, F 98.9/100; 2+2 primary **H +9.5 [1.2, 18.5]** (dev only) |
| slb_b1eq_notesc_s0 / _s1 | same | notes, 32k | ds-flash→ds-flash | 336/178 | 0,1 | 0.552/0.470 | controlled | H 82.1/84.5, F 100/97.9 |
| slb_b1eq_swm_s2 | same; robustness | SWM, 32k | ds-flash→ds-flash | 336/178 | 2 | 0.345 | controlled | H 97.6, F 100; 3+3 H +10.7 [3.6, 17.9] |
| slb_b1eq_notesc_s2 | same | notes, 32k | ds-flash→ds-flash | 336/178 | 2 | 0.448 | controlled | H 84.5, F 97.9 |

---

## Phase II — AutomationBench NEO and acceptance (2026-12-10)

| run_id | benchmark / type | condition | models | tasks (learn/test) | cost $ | status | headline |
|---|---|---|---|---|---|---|---|
| p2dev_skills_smoke (wave 2) | AB dev, skill synthesis | swm2.skills smoke | ds-flash | 4 synth calls | 0.0274 | smoke | 0 L1/L2 initial; validation bugs found and fixed |
| p2dev_wm_llmbase | SLB dev replay; LLM-without-WM baseline | WM team wave 3 | ds-flash | — | 0.137 | controlled | WM beats freq on banking (log-loss); LLM beats WM on toy; B(ii) mixed |
| p2dev_slb_v2_pilot | SLB banking_l1 W0 only (n=41) | SWMv2Method pilot | ds-flash→ds-flash | —/41 | ≤0.247 | pilot | H 100.0 / F 92.0; orientation only; not a comparison |
| p2acc_live_A_20261209 | AB dev, 40 tasks | round-1 live A | ds-flash | 40/— | 0.5486 | controlled | **A FAIL**: pred ablation 0 (4 hyps); kind table complete; provenance 1.0 |
| p2acc_live_E_20261209 | AB dev, 30+30 ON/OFF tasks | round-1 live E | ds-flash | 30/30 | 0.5419 | controlled (resumed) | **E PASS (mechanism)**: 25 chains, 17/30 ON eps; ON−OFF −0.071 [−0.218, +0.079] |
| p2acc_live_H_20261210 | AB dev, 2,919 entries | round-1 live H | ds-flash | — | 0.011 | controlled | **H FAIL**: recall 0.743 < 0.8; miss cause = global BM25 (diagnosed, fixed scope-local 01:18) |
| IR2_20261210 (I-R2) | AB dev marketing M[0:10] | round-2 I | ds-flash | 10/— | 0.1011 | controlled | **I PASS**: 7/7 digests equal; 2/39 write refusals |
| A task ablation (p2acc_live_A_taskablation) | AB dev, 35 unseen sales tasks × 3 reps; PRE-REGISTERED | learned − fresh repository | ds-flash | 35×3 probes | 1.3009 | controlled | **CONFIRMED: +0.1748 [+0.0813, +0.2736]** score; success +0.152 [+0.038, +0.286] |
| p2dev_skills_resynth_s0 (item-A resynth) | AB dev, 13 unit keys; PRE-REGISTERED | skill re-synthesis, production provenance | ds-flash | — | 0.3457 | controlled | 9 admitted_L1 (advise), **0 L2**; criterion (≥3 L2) **NOT MET** |
| neo_ab_pilot (swm_pro_1x + swm_flash_1x) | AB dev pilot, 10 tasks each | NEO pilot | ds-pro / ds-flash | 10/10 | 0.9394 | pilot | **GO**: ≥1 natural ep; 0 test_dev/reserved; $0.0060–0.0076/ep |
| swm_pro_1x main build | AB dev, 100 learning tasks | NEO main build | ds-pro | 100/— | 7.49 (of $25 cap) | controlled | **COMPLETE 100/100**; ended 12:20 UTC 2026-12-10 |
| swm_flash_1x main build | AB dev, 100 learning tasks | NEO main build | ds-flash | 100/— | (of $25 cap) | controlled | **COMPLETE 100/100**; ended 10:52 UTC 2026-12-10 |
| practice pilot 20261210q | AB dev, 10 tasks; first attempt | practice pilot (sw_port) | ds-flash | 10/— | 0.1772 | failed | rc 1 at task 4; parse_function bug; fixed in 7147da9 |
| practice pilot 20261210r | AB dev, 10 tasks; PRE-REGISTERED rerun | practice pilot (sw_port) | ds-flash | 10/— | 0.5761 | controlled | **GO**: 10/10, 26 natural pool eps, **1 L2 skill** (s-mark-gmail-message-read-v2), $0.058/task |
| AR2_20261210 (round-2 A) | AB dev, 40 tasks; PRE-REGISTERED | round-2 A | ds-flash | 40/— | (of $4.65 cap) | controlled | **A FAIL**: missing "mechanism" kind; skill kind blocked; provenance 1.0; evidence_resolves 1.0 |
| BR2_20261210 (round-2 B) | AB dev, 40 tasks; PRE-REGISTERED | round-2 B (prequential) | ds-flash | 40/— | 0.0660 | controlled | **B FAIL**: prequential accuracy 95.75%, n=1484; criterion not fully met |
| ER2_20261210 (round-2 E) | AB dev, 30 tasks × 3 reps; PRE-REGISTERED | round-2 E (ON vs OFF) | ds-flash | 30/— | 2.0988 | controlled | **E PASS**: ON−OFF cluster CI95 [−0.0287, −0.0968, +0.0379]; lower bound −0.0968 > −0.10 |
| GR2_20261210 (round-2 G) | AB dev; PRE-REGISTERED; cap $1.45 | round-2 G (compression) | ds-flash | — | 0.4429 | incomplete | interrupted at 53/105 probes; needs full restart; partial archived at round2/G_interrupted_20261210/ |
| H2-learn / H2-label | AB dev hr app; PRE-REGISTERED | round-2 H2 (retrieval) | ds-flash | — | 0.4314 | partial | learn and label complete rc 0; gold sha256 fe5a64ed…df4 committed; **H2-measure PENDING** |

---

## Experiments NOT yet run (pending or blocked)

| experiment | blocker | priority |
|---|---|---|
| NEO test phase (81 tasks × 2 reps + variants) | needs container; off-peak | HIGH |
| NEO practice full build (swm_flash_1x_practice) | needs container; off-peak | HIGH |
| G-R2 restart (53/105 done; full restart needed) | needs container; off-peak | MEDIUM |
| H2-measure (probe recall on round-2 H2 gold) | G-R2 must complete or be marked done first | MEDIUM |
| Skills paid smoke (ab dev, ≤$0.50) | fourth review: "do not release execute"; R2.8b fixes + narrow re-check needed | BLOCKED |
| SLB v2 full comparison (2+2, banking_l1 and l2) | estimate $5.7 for 2+2 on banking_l1; not budgeted | LOW |
| SLB drift run for criterion F | pre-registered design exists; no budget allocated | LOW |
| Skill ON/OFF evaluation | requires practice build to complete first | DEFERRED |
