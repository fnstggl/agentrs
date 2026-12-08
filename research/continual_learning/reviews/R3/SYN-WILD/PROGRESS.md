# SYN-WILD progress (Round 3, session 2; CPU 49, 1 thread)

- [~23:05 UTC] Started. Read preamble, README, STATUS, RECOVERY, SCHEMA, BRIEF, DIRECTIVE Part 5 §1-6, §11-§23, §25, §29-§30, §36, Part 6, R2 SUMMARY.
- Next: read ROUTING_IMPOSSIBILITY, FORGETTING_TAXONOMY, THEORY-R2, bench calibration, CONSOLIDATED_REVIEW Q7, REPRO-1, H1/H3 proposals, evalx/bench code.
- [22:58 UTC] Read ROUTING_IMPOSSIBILITY, FORGETTING_TAXONOMY, FORGETTING_THEORY §2.4/§9/§10, CONSOLIDATED_REVIEW §1/M11/Q7/§7.3/§8,
  bench CALIBRATION + generators E-B1/2/3/4/7/8/9, evalx README/PROTOCOL, RES-G learners (certzero etc.), REPRO-1 projection,
  R2-CAP on H1, R2-GEN progress, audit §11, cam_rehab A/B progress.
- Design chosen: CRISP (Certified-Region, Interference-driven Split-or-Pool evidence learner). Next: write PREDICTIONS.md
  (pre-registration, before any check touches E-B data), then checks/crisp0.py on E-B7 (calib, overlap) and E-B3 (calib), dev seeds 0-2.
- [23:05 UTC] PREDICTIONS.md written (+ pre-run amendment ~23:01, before the 23:04 smoke run, splitting banded/sealed). checks/crisp0.py + run_checks.py written.
  Smoke cell E-B7 calib W2-banded s0 (8 s). Running the full pre-registered cell set in background on CPU 49:
  log checks/run_prereg.log, outputs checks/out/*.json (resumable).
- [23:15 UTC] Pre-registered cells DONE (27 cells, ~8 CPU-min): scored in DESIGN.md §8.1 (sealed E-B7 bitwise holds;
  phase-2 acquisition, banded 0.005, overlap, E-B3 fragmentation refuted). Post-hoc CRISP-0b (checks/crisp0b.py, F1-F4)
  running: E-B7 calib banded+sealed seeds 0-5 and E-B3 seeds 0-2 only (overlap dropped for the 30 CPU-min budget);
  log checks/run_posthoc.log, outputs checks/out_posthoc/. Budget used so far ~10 CPU-min.
- [23:16 UTC] DESIGN.md §0-§7, §8.1-8.2, §9 written; KB_ENTRIES.md written (C-SYNWILD-1..10, Q-1..5, D-1..2).
  PREDICTIONS.md §C added (post-hoc confirmation predictions for seeds 3-5, before those cells ran).
  Next: when out_posthoc lands -> summarize.py out_posthoc, fill DESIGN §8.3, final status line, hand-back.
- [23:17 UTC] Budget control: post-hoc list reduced to E-B7 calib 0b-banded s0-s5, 0b-sealed s3-s5 (the §C confirmation
  seeds; sealed s0-s2 dropped) and E-B3 0b-tensor s0-s2. Expected total CPU for all checks ~25 min.
- [23:22 UTC] Budget: banded s5 cell killed (s4 took 171 s); remaining post-hoc list = sealed s3-s5 + E-B3 0b-tensor s0-s1.
- [23:27 UTC] CRISP-0b sealed s3-5 not bitwise (seal after an in-band global move in the same batch) -> CRISP-0c (seal_revert) added; PREDICTIONS §C-addendum C7.5 written before 0c runs; 0c sealed s0-5 queued after E-B3 0b.
- [23:30 UTC] Filter accident: '0b-sealed_s3' also matched overlap cells (2 overlap sealed cells ran, ~4.6 CPU-min, kept as extra data). Killed; final list: calib 0c-sealed s3-5 + E-B3 0b-tensor s0-1. Est. total check CPU ~28 min.
- [23:36 UTC] ALL CHECKS DONE (25.5 CPU-min recorded + ~2 min killed partial cells; CPU 49 only). DESIGN.md complete
  (§8.3-8.4 post-hoc 0b/0c; E-B3 broken by 0b fixes reported). KB_ENTRIES.md final (C-SYNWILD-1..12, Q-1..6, D-1..2).
  Nothing running. Next: hand-back.
