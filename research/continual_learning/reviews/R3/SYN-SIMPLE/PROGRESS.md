# SYN-SIMPLE progress (Round 3, session 2; CPU 54, 1 thread) — DONE

## State: DONE (nothing running)
Deliverables: DESIGN.md (§1-§7 design + pre-registered predictions; §8 feasibility checks), KB_ENTRIES.md,
PREREG_FROZEN_DESIGN.md (verbatim copy at the freeze), checks/ (prototypes, scripts, raw outputs, summaries).

## Pre-registration freeze
- 2026-12-08T23:03:30Z: DESIGN.md §1-§7 (+ §8.0 check A) frozen BEFORE any check touched an E-B family.
  Verbatim copy: PREREG_FROZEN_DESIGN.md, sha256 aa2fd7483e0dd9a69b23a95fd4ab47d02651f5847d1cfea56b82325074d18738.
  §5 not edited afterwards except markdown escapes of '|' in three cells (recorded at the end of DESIGN.md §8.1).

## Log
- 22:45 read preamble, README, RECOVERY, STATUS, SCHEMA, R3 BRIEF; DIRECTIVE Part 5 §1-6, §11-§30, §36, Part 6;
  R2 SUMMARY, R2-ROUTE_on_H3, CALIBRATION.md, baselines_sanity REPORT/TABLES, REPRO-2 index/baselines,
  CONSOLIDATED_REVIEW §1/M4/M5, ROUTING_IMPOSSIBILITY §1-2, FORGETTING_TAXONOMY §1, E-A1b RESULTS head, E-B1..E-B12
  manifests + generator docstrings, evalx README/PROTOCOL/learners, neural_replay, analytic, CAM audit summary + §11,
  REHAB-A/B PROGRESS; after the freeze: R2-GEN_on_X1 / R2-GEN_on_H2 verdicts.
- 23:00 check A (IMPL-N sanity streams cls/comp; not E-B): checks/check_a_sanity_streams.py, rex.py,
  out_a/SUMMARY.md.
- 23:03 freeze (above).
- 23:05-23:23 check B (dev seeds 0-2, BENCH in-process harness, byte-matched replay/ridge): rex2.py, check_b_eb.py,
  run_queue_b.sh, run_queue_b2.sh -> out_b/*.json (0 failed), out_b/SUMMARY.md (summarize_b.py). Verdicts per
  prediction in DESIGN.md §8.1.

## Re-run
    PYTHONPATH=src taskset -c 54 env OMP_NUM_THREADS=1 /workspace/venvs/clr/bin/python \
        reviews/R3/SYN-SIMPLE/checks/check_a_sanity_streams.py cls|comp
    reviews/R3/SYN-SIMPLE/checks/run_queue_b.sh; reviews/R3/SYN-SIMPLE/checks/run_queue_b2.sh   (resumable)
    PYTHONPATH=src python reviews/R3/SYN-SIMPLE/checks/summarize_a.py; ... summarize_b.py

## Not done
- No sealed seeds, no clr.evalx runs (library implementation is Phase 5, other team).
- Not run: E-B2, E-B8 h10000, E-B10, E-B11, E-B12 16 KiB, ablations PX2/PX3, protected-set P3e, E-B6 per-channel
  metric. Prototype lacks integrity manifest / load_state_dict / protected set / LRU eviction.
