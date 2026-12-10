# Team G (Experiential intelligence) — progress log

Brief: implement PolicyDesk-1k Stage 0 exactly as Team J designed it (`dni/teams/J/DEMO_DESIGN.md`), run gates
G1-G5, then RQ-D research (SYNTHESIS.md, PROPOSAL_G1.md) and, if CPU allows, one small discovery experiment.
CPU: 103 only at first (shared with one light team), one heavy process at a time; from 08:33 also CPUs 100-102 (coordinator), one process per CPU.

## Running / recorded processes (kill or wait only on these PIDs)

| started (UTC) | PID | what | log |
|---|---|---|---|
| 2026-12-10 05:56 | 191310 (subshell) / 191312 (wrapper) | first G1/G2 launch — killed by me at 06:00 and 06:12 (views regenerated after form-novelty fixes). Lesson: `$!` from a backgrounded compound gives the subshell PID, not the wrapper; the wrapper 191312 survived the first kill and started a second (blind) job (PID 195699, killed 06:12, its partial output deleted) | – |
| 2026-12-10 06:00 | 195764 | `run_gate_g1g2.sh` — killed by me 06:11 (replaced by bounded script; outputs resume) | runs/w0/gate_g1g2.log |
| 2026-12-10 06:11 | 216897 | `run_gate_g1g2b.sh` — killed by me 06:12 (limits reduced) | – |
| 2026-12-10 06:12 | 219866 | `run_gate_g1g2c.sh` — killed by me 06:19 (limits reduced again: CPU 103 shared three ways) | – |
| 2026-12-10 06:52 | 263476 | `run_post.sh` first launch — killed by me 07:05 while still waiting (added a 1.7B CoT probe) | – |
| 2026-12-10 09:11 | 410471 | `run_eg1_ablation.sh` (CPU 102): E-G1 ablation, base without the unsolved partial-label records | runs/eg1/ablation.log |
| 2026-12-10 08:54 | 391701 (wrapper); lanes 391703 (CPU 101), 391704 (CPU 103) | `run_eg1_seed1.sh`: E-G1 second seed: ops on CPU 101 now, base on CPU 103 after laneB | runs/eg1/seed1.log |
| 2026-12-10 08:45 | 385077 (wrapper); lanes 385079 (CPU 100: train + eval base after lane 363357), 385080 (CPU 103: eval ops + fresh-process restart eval after ops training 342911), 385081 (CPU 101: eval blind after lane 363358) | `run_eg1_parallel.sh`: E-G1 remainder in parallel. The sequential wrappers 278148 (post chain) and 342906 (run_eg1.sh) were killed by me at 08:44; their ops-training child 342911 was left running | runs/eg1/parallel.log, laneA/B/C.log |
| 2026-12-10 08:34 | 363355 (wrapper); lanes 363357 (CPU 100), 363358 (CPU 101), 363359 (CPU 102) | `run_lanes.sh`: extra CPUs 100-102 granted by the coordinator at 08:33 -> extend reader checks (1.7B A* to 200; 0.6B A* + A0 to 300; 360M A* + A0 to 300) and a second 0.6B CoT probe (12 items) | runs/w0/lanes.log, lane10{0,1,2}.log |
| 2026-12-10 07:05 | 278148 | `run_post.sh 228104`: waits for 228104, then G5 rerun, CoT probes (0.6B, 1.7B), memory-arm smoke streams, `run_eg1.sh` (E-G1) | runs/w0/post.log |
| 2026-12-10 06:19 | 228104 | `run_gate_g1g2d.sh` (15 items / family: 360M A* + A0, Qwen3-0.6B A* + A0; 10 / family: Qwen3-1.7B A*) | runs/w0/gate_g1g2d.log |

## Log

- Read preamble, charter, frontier, DIRECTIVE Part 7 §6/§10/§15, J's DEMO_DESIGN and BENCHMARK_AUDIT.
- Wrote the generator (`policydesk/`: world, stream, testsets, gate) and the shared decoder (`demo/decoder.py`,
  tree-attention candidate scoring; self-test vs naive scoring: max error 1.1e-5 (135M), 6.8e-6 (Qwen3-0.6B)).
- Smoke test (world 0, 10 items, 360M + oracle): the design's mean-log-prob rule favours long multi-token codes
  (escalate:new_payee_review) and the sum rule favours `approve`; both rules plus a content-free-calibrated rule
  ("pmi") are recorded from the same forward pass.
- Launched G1/G2 evaluations (PID above).
- 06:00-06:20: novelty fixes (N2 / N3 account surface, X2 head, X1 wording, C2 composition constraint), checks.py
  (G4 novelty + G3 copy baselines), env.py (separate learner process over a JSON pipe + byte audit), learner_stub.py,
  test_policydesk.py (6 tests pass). Byte audit PASS over 2,944 messages; two env runs bitwise identical.
- G3 copy baselines (full test set, oracle stream labels): NN-copy BM25 0.41 / MiniLM 0.48 on N2 ∪ N3; X3 lower-bound
  strategy 1.00.
- Literature: six parallel full-text reads (SEAL + code, STaR / ReST-EM / RFT, GKD + on-policy blog + MiniLLM, SDFT /
  RL's Razor / Padmanabhan / Snell / Cartridges, Lampinen / Treutlein / Balesni / Wang, NSR / complementary labels /
  unlikelihood / AZR) -> SYNTHESIS.md, PROPOSAL_G1.md.
- 360M A* (150 items): pooled N2 ∪ N3 0.12-0.13 under all three scoring rules -> G1 FAIL (stop rule < 0.4).
- Memory comparators written (demo/memory_arms.py: cache, knn, bm25, hybrid, rulenotes, selfnotes); R3 inducer
  checked offline: the generic-feature tree finds only 8 leaves, because the frequency learner's records verify no
  hidden-rule case. New actor `explore` (most frequent first, then 2 random) -> runs/w0/env_explore: 640 solved, 101
  hidden-rule cases verified. E-G1 uses these records.
- E-G1 learner (demo/ft_learner.py): packed tree-mask scoring verified against naive scoring (max err 7.6e-6);
  LoRA on the top 10 layers bounds the backward cost (~5 CPU-s per record for a full backward).
- Queue after the gates: G5 reader determinism (g5_determinism.py), memory-arm smoke stream, E-G1 (run_eg1.sh).
- 07:04-07:12: Qwen3-1.7B A* (100 items): pooled N2 ∪ N3 0.20-0.23, N1 0.53, C1 / X1 / X3 0. Qwen3-0.6B A0 done.
- 07:13: `stage0_report.py --record` -> LOG be301d4707eb (A* 360M), d132e65ed3ea (A* 0.6B), 876d71465a53 (A* 1.7B),
  9c809ab330c1 (A0 360M), 764e9882bb12 (A0 0.6B), 0d07933d755e (G3), 68354d960850 (G4 + G5). G5 reader rerun 20 / 20
  bitwise identical.
- 07:13-08:03: CoT probes -> LOG 2a40ee55a18c. Qwen3-0.6B thinking 8 / 12 single cases (vs 0 / 12), 128 CPU-s per
  item; Qwen3-1.7B thinking 2 / 4 on X1 / C2 / X3 (vs 1 / 4), 331 CPU-s per item.
- 08:03-08:16: memory-arm smoke streams (cache, bm25, hybrid, rulenotes, selfnotes; 135M): all protocol-clean (0
  audit violations). Mean-rule actor solves 1 / 20; 135M self-notes are degenerate.
- 08:16: E-G1 started (run_eg1.sh, child of post chain 278148; its wrapper printed pid 342906). Train ops ≈ 4.2 CPU-s
  per record (600 records).
- Remaining: E-G1 results -> eg1_report.py --record; STAGE0_REPORT §7; final report.
- 08:33: the coordinator granted CPUs 100-102. Reader checks extended (360M and 0.6B A* + A0 to 30 per family,
  1.7B A* to 20) -> LOG cf490cef8918, df6608ba8531, 172cd08d18c1, 23f560691907, ffb6a2f2f6ce, 035c335a3d00 (G3),
  370de0271df8 (G4 + G5). Verdicts unchanged. Second CoT probe -> f6a1ae5de478 (0.6B single cases 14 / 20 vs 0 / 20).
- E-G1 finished (4 CPUs in parallel; 2 seeds + a no-unsolved ablation) -> LOG 69ca5e467c83 (base), efa3f3b68b7f (ops),
  a40dd86305e6 (base s1), 6275098c2759 (ops s1), e4d28cb2b448 (no unsolved records). Restart of the ops adapter is
  bitwise identical.
- 09:45: **all processes finished; nothing of Team G is running.** Deliverables: STAGE0_REPORT.md, SYNTHESIS.md,
  PROPOSAL_G1.md, PROPOSED_REGISTRY_EDITS.md, FAILED.md, results/*.json, code in policydesk/ and demo/.

## How to resume

- Recompute everything from raw files (runs/, gitignored), using the venv python with PYTHONPATH=src:. from the
  research root:
  - `stage0_report.py`
  - `diag_stage0.py`
  - `cot_report.py`
  - `eg1_report.py`
- Next experiment: H-G3 (STAGE0_REPORT.md §8). First apply the form fixes in PROPOSED_REGISTRY_EDITS.md, then
  LoRA-train a 360M reader on single-case oracle-in-context items from dev worlds 100-119, then re-run G1-G3 on world
  0.
