# K / I1 critic progress

**State: COMPLETE (2026-12-10).** The deliverable is `CRITIQUE.md`; the critic brief is in `PROMPT.md`.

**Done:**
- Read I1's primary artefacts.
- Recomputed I1's load-bearing numbers (`recompute.py`).
- Audited the novel probes (`novelty.py`).
- Ran two ablations on CPU 103 with one thread, each run under 1 minute (`ablate.py`, `compare_ablation.py`):
  - cache-only (MDL abstraction disabled);
  - oracle raw memory with m_ret = 1.

**PIDs:** none left running. All runs were foreground and wrapped in `timeout 120`.

**To resume:** use `CRITIQUE.md` §5. Each ranked objection names the experiment that resolves it.
