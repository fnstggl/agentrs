# P3_J progress (Team J: integration & reliability)

Task: reconstruct research state; write NEXT_SESSION.md, EXPERIMENTS_REGISTRY.md, report/P3_ACCEPTANCE_RECONCILIATION.md,
update STATUS.md/TODO.md, hand back archaeology/P3_J.md. $0, no git commits.

## Status
- [x] Read P3_BRIEF.md (2026-12-11)
- [x] Read docs (STATUS, TODO, LEDGER last 60 entries, EXPERIMENTS, ARCHITECTURE_V2 §9, NEXT_SESSION.md, round-2 logs A/B/E/G/H2/I, P2_round2_progress.md, go_no_go.md, P3_J/PROGRESS notes)
- [x] Ledger sums and key facts extracted from LEDGER.md entries (Phase I: lines 1–529; Phase II: lines 530–1057)
- [x] Write deliverables: all five files complete (see below)
- [x] DONE: hand-back written

## Deliverables written (2026-12-11)
- `swm/STATUS.md` — updated: Phase II deliverables table, new P2 items, current live evidence section
- `swm/TODO.md` — updated: completed items cleared; Phase III priorities (Teams A–D); pending experiments
- `swm/EXPERIMENTS_REGISTRY.md` — new file: all Phase I + Phase II experiments in table format
- `swm/report/P3_ACCEPTANCE_RECONCILIATION.md` — new file: A–J criteria, thresholds, Phase I + II verdicts
- `swm/archaeology/raw/P3_J/PROGRESS.md` — this file, all milestones marked done

## Notes
### Phase I notes (LEDGER 1-529, EXPERIMENTS.md, STATUS/TODO dated 12-09 21:12 = Phase I only)
- STATUS.md/TODO.md last updated 2026-12-09 21:12: Phase I only, no Phase II at all. EXPERIMENTS.md Phase I only.
- BUDGET.md last row 04:02 12-10 (cap 87.35, ledger $29.21).
- SLB key: b2eq (held-out, prereg 10:21): SWM-notes H -4.3 [-10.2,1.6] (2+2), 3+3 -3.4 [-9.1,2.3]; SWM learn 32-37% cheaper.
  b1eq (dev, prereg 20:06): +9.5 [1.2,18.5] 2+2; 3+3 +10.7 [3.6,17.9]. F11 exam eq b2: +0.2 [-12.2,12.0] FAIL.
  GLM b1: +1.6 [-4.4,7.1]. DS b1 +42.3 and b2 +3.0 CONFOUNDED (learner budget exhaustion 09:10).
  Retention chains DS: SWM 100->100, notes 89.6->89.6 (1 seed, notes confounded 57% no-update).
  AB pilot ab_pilot_swm_s0 3/12->5/12 not evidence; 0 skills admitted. F1 fails on held-out.
- Frozen learner commit bcfaed8; b2eq at 35145c1; retry 7b1e40c.
### Phase II notes (LEDGER 530-1057; LEDGER last entry 00:32 12-11)
- 22:26 P2 start; audit corrections: AB pilot gate was OFF (6 skills ungated); skills.py not a sandbox; SLB SWMMethod never calls learner/agent/skills.
- AB reservation raw/P2_env/ab_reservation.json sha a33aabc5; amendment 1 -> AB_HO_APPS 77.
- 23:38 "admitted_L2" send_gmail_message RETRACTED (00:10 review 1). Reviews 2,3 NOT clean; review 4 (03:40) no wrong execute write; 04:14 recheck: do not release execute; threat model scoped.
- Live acceptance (snapshot dd21e40, $1.3946/2.50): E PASS mechanism (25 chains/17 of 30 ON eps; ON-OFF -0.071 [-0.218,+0.079]); A FAIL (pred ablation 0, 4 hyps); H FAIL recall 0.743<0.8 at 2919 entries (global BM25 cause; fixed scope-local 01:18).
- Toy fakes: E,G,H,I pass; A,B,F,J fail; C,D blocked then toy C/D/J all FAIL (01:01) [fake LLMs, mechanics only].
- WM LLM-base (p2dev_wm_llmbase $0.137): B(ii) mixed; toy LLM more accurate.
- SLB v2 pilot banking_l1 W0 (p2dev_slb_v2_pilot) H 100 / FS 92 n=41, orientation only; full comparison not started (est 2+2 $5.7).
- A task ablation (prereg 065d7be): +0.1748 [+0.0813,+0.2736], success +0.152 [+0.038,+0.286] (0.371 vs 0.219), $1.3009.
- I-R2 PASS live 04:33 ($0.1011). Round 2 frozen snapshot r2_940c21a3f880, caps A+plain 4.65,B .27,E 3.15,G 1.32(->1.45),H2 2.51,I .20; total 12.00; $6.17 spent at 00:32.
- item-A resynth p2dev_skills_resynth_s0 $0.3457: 9 admitted_L1 advise, 0 L2 -> prereg criterion (>=3 L2) NOT MET.
- MAP team: swm2/map 11 svc 93 routes. NEO: partition sha 6498ad8f; PREREG_neo_ab_dev cfed7cac (2443057); amendment 1 93d28ce PREREG c4f916b3; pilot $0.9394 GO.
- Main builds swm_pro_1x (cap 10.80) & swm_flash_1x (cap 2.50) complete 100/100 (12:20, 10:52 12-10). NEO total cap $25, $7.49 spent at 00:28.
- Practice PREREG 64883d0 sha 9162221f; amendment P2 cc191de sha 3a64b90d; pilot 20261210q failed rc1 ($0.1772); rerun 20261210r GO (26 natural pool eps, $0.058/task; 1 L2 s-mark-gmail-message-read-v2).
- variance-check 15/35 discordant 42.9% -> 2 reps. import-round2 +105 rows.
- H2 gold sha fe5a64ed. G-R2 interrupted 53/105 $0.4429; restart in full, cap -> $1.45.
- DeepSeek ledger $44.45 at 00:28 12-11.
### ARCHITECTURE_V2 (draft 0.5) notes
- §9 criteria A-J thresholds (verbatim in file lines 306-317). §9.1 status table as of 01:03 12-10: A FAIL, B not met, C FAIL(mech), D FAIL(mech), E PASS(mechanism), F FAIL(toy), G pass(mech), H FAIL (0.743), I pass(mech)+supp live, J FAIL.
- §9.2 G-R2: deployed vs raw counterfactual of A-R2 S[0:40]; >=30% smaller entries&tokens; probe S[52:87]x3; equivalence lower bound > -0.10.
- §14 round 2 changes R2.0 (50 turns) ... R2.8b; §15 round 3 (map, sw_port, neo_ab). §15.3 status 05:45.
- §10 comparison conditions; §12 budget est. campaign $150-250.
### REPORT/SPEC/CAM notes
- REPORT.md is Phase I only (draft 2026-12-09); F1-F12 table §5: F1 fails, F2 not tested, F3 passes (cost), F4 not tested, F5 does not pass, F6 not supported, F7 not supported, F8 not tested, F9/F10 not tested, F11 fails, F12 partially.
- SPEC v0.7 Phase I. CAM_INTERFACE: bridge 1 implemented (src/swm/adapters/cam2.py, test_cam2_bridge.py), bridge 2/3 design only; no CAM run.
