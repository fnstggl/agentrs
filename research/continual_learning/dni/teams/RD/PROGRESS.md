# Team RD — progress log (resume from here)

Brief: DIRECTIVE Part 7 §8 (RQ-B: can the model continually learn better features?), CPUs 50-51, dir dni/teams/RD/.
Hypotheses: H-B1 (immutable families + exact heads), H-B2 (statistic transport), H-B3 (residual-driven vs random features).

## 2026-12-10
- 04:23 read AGENT_PREAMBLE, CHARTER, FRONTIER, TEAMS, DIRECTIVE Part 7 §6/§8/§11, theory/ICL Q5, FORGETTING_THEORY §7,
  kb claims on backfill (C-ICLMATH-11, C-THEORY-14, C-RESG-6, C-SYNVCEN-2).
- 04:25-04:44 three literature readers (analytic CL incl. DPCR; drift compensation SDC/EFC/LDC/ADC/FeTrIL/BCT/FCT;
  growth/protection Cascor/GrowNet/PNN/GPM/Ramasesh/REMIND/CaSSLe). Their reports feed SYNTHESIS.md.
- 04:45 CPU timing (1 thread): family CNN c=16 0.6 ms/img train; mono c=45 2.9 ms/img train.
- 04:56 launched seed-0 E1/E2 queues: CPU50 PID 121755 (mono-ft, mono-joint, iff-ce, iff-rand), CPU51 PID 121756
  (mono-rep, iff-res, iff-lat, mono-rand, mono-rep --mem 5500). Logs in logs/, results in runs/e1_*.json.
- 05:00 THEORY.md written (RD-1..RD-6). 05:03 E3 (run_e3.py, seed 0, 110 CPU-s) done -> runs/e3_s0.json.
- 05:10 SYNTHESIS.md written from the three literature reports.
- 05:10 E3 seed 1 done; E3 recorded (794087e88fc6, 5466da9f6b79; decision discard for compounding — prior saturates
  after 10 classes; RD-2 M-invariance of the full-data probe confirmed).
- 05:12 added mono-fd arm (feature distillation, --beta 10) to run_e1.py for PROPOSAL_RD3 T4; drafted PROPOSAL_RD1/2/3,
  PROPOSED_REGISTRY_EDITS.md, analyze.py, score.py.
- 05:22 seed-0 mono-ft / mono-rep done (see analyze.py output). E2 headline (s0): mono-ft final old+new avg: own 0.099,
  stale ridge 0.096, transported linN 0.270, oracle (data) 0.393; fraction of stale->oracle OLD-task gap closed by linN
  0.93 (after task 1) declining to 0.60 (task 7) = compounding. mono-rep(2000): own 0.316, linN 0.357, oracle 0.426.
  Held-out probe rises under FT 0.548 -> 0.653 (p10 0.261 -> 0.321), under replay -> 0.642 (p10 -> 0.366).
- 05:25 chained queues: q50b PID 145770 (mono-fd 0, iff-ce 1, iff-rand 1, mono-ft 1) after q50; q51b PID 145771
  (iff-res 1, mono-rep 1, mono-fd 1) after q51.
- 05:25 E4 (FMH-LA pilot, run_e4.py) queue on CPU51 (time-shared), queue PID 153000: seeds 0,1 x budget {all, 6.16MB}
- 05:50 HANDBACK (forced). Recorded mono-ft_s0 (E2), mono-rep_s0, mono-joint_s0, iff-res_s0 via record_e1.py.
  STILL RUNNING (my PIDs, leave or let finish): q50 121755 (iff-ce 0, iff-rand 0), q51 121756 (iff-lat 0, mono-rand 0,
  mono-rep 0 --mem 5500), q50b 145770 (mono-fd 0, iff-ce 1, iff-rand 1, mono-ft 1), q51b 145771 (iff-res 1, mono-rep 1,
  mono-fd 1), qe4 153000 (E4 s1 budget 6.16MB). To resume: python analyze.py; record each new run with
  record_e1.py <key> <head> <hyp> <decision> "<reason>"; decisive H-B1/H-B3 check = iff-ce/iff-res probe vs iff-rand
  at equal dim (kill test K1 in PROPOSAL_RD1). E4 (FMH-LA) s0: full latent archive 0.335, 6.16MB 0.317, probe 0.55
  (< mono-rep 0.642): frozen task-0 stem is the bottleneck -> not recorded yet (runs/e4_*.json).
- iff-rand_s0 / iff-ce_s0 recorded. Learned families add only +0.03-0.04 probe over random at equal dim.

(moved by coordinator from a misplaced research-root PROGRESS.md, 2026-12-10)
- 05:45 E4 (FMH-LA pilot, run_e4.py) queue on CPU51 time-shared, PID : seeds 0,1 x budget {all, 6.16MB}
