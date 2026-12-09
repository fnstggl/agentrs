# ADV-EMP progress (Round 4, session 2) — DONE (nothing running)

Lens: executable counterexamples. Designs: REX (SYN-SIMPLE), CRISP (SYN-WILD). CPUs 50, 55; 1 thread per process;
never more than 2 processes. Prototypes imported read-only from reviews/R3/*/checks (never edited).

Deliverables
- ADV-EMP_on_REX.md, ADV-EMP_on_CRISP.md (reviews), ADV-EMP_KB_ENTRIES.md (C-ADVEMP-1..12, Q-ADVEMP-1..4, D-ADVEMP-1..2)
- checks/ADV-EMP_on_REX_{gate,context,switch,falsespawn,persist,budget}.py
- checks/ADV-EMP_on_CRISP_{poolrule,regions,coverage,growth}.py
- checks/ADV-EMP_summarize.py -> checks/ADV-EMP_out/SUMMARY.md (all tables); raw JSON per cell in checks/ADV-EMP_out/
- checks/ADV-EMP_out/ADV-EMP_notes.log: killed run + post-hoc declaration (EV-pool-t100) with its outcome

Timeline (UTC): 23:4x read; 23:5x-00:00 REX gate / context / switch / false-spawn / persistence / budget; CRISP
coverage; 00:00-00:40 CRISP growth (E-B8 h100, h1000 capped at 15 CPU-min, shift 120/1000), regions (E-B7 calib/gap,
E-B3 BC.3), pool rule (fresh seeds 6-8, EV variants); 00:40 reviews + KB written.

Compute (approx. CPU-min): gate 14, context 7, switch 4, false-spawn 2, persist+budget 1, coverage 1, regions 13,
growth 20, pool rule ~50 (includes an uncapped EV-pool E-B3 cell killed at ~15.5 min — the only check above the
20-CPU-min cap; recorded in ADV-EMP_notes.log). Total ≈ 2 CPU-h.

Re-run: see each script's docstring (PYTHONPATH=src taskset -c <cpu> env OMP_NUM_THREADS=1 ... python <script>);
outputs are resumable (existing JSON cells are skipped).

Not done: CRISP W3-W5 (not implemented by the designers); REX protected set P (no code); REX LRU eviction (prototype
blocks instead — only the blocked behaviour was tested); E-B8 h1000/h10000 for CRISP beyond shift 120 (compute);
independent evaluator / sealed seeds (Round 5).
