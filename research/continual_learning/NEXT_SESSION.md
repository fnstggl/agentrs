# NEXT_SESSION — exact resume state (coordinator keeps this current)

Last update: 2026-12-08 ~21:55 UTC, session 2, after launching wave 1.

1. `git fetch origin research/cam-continual-learning`; worktree `/workspace/agentrs-wt-clr`; check `git status` for
   uncommitted agent output (agents write files, only the coordinator commits — commit what they left).
2. Read `STATUS.md` (team table: which wave-1 teams were running) and each team's `PROGRESS.md`:
   `proposals/H1/FINALIZATION.md` (+ marker `proposals/H1/FINAL`), `reviews/R2/*` (6 lens reviewers × 2 targets +
   THEORY-R2), `experiments/E-A1b/`, `reviews/repro/REPRO-{1,2}_PROGRESS.md`, `kb/LIT_MATRIX_README.md`,
   `lit/SYNTH_PROGRESS.md`, `src/clr/evalx/PROGRESS.md`, `src/clr/bench/PROGRESS.md`, `cam_rehab/{A,B}/PROGRESS.md`,
   `observatory/PROGRESS.md`.
3. A team whose deliverables are incomplete and that is not running: relaunch it with its original brief (the briefs are
   reconstructible from STATUS.md + its PROGRESS.md) telling it to resume from its PROGRESS.md.
4. Merge every team's `KB_ENTRIES.md` into `kb/claims.md`, `kb/open_questions.md`, `kb/disagreements.md` (append).
5. Then wave 2 (RECOVERY.md §8 step 4): Round 3 synthesis → Round 4 adversarial review → V0–V3 on the hardened
   evaluator → Observatory refresh.
Tests: `cd research/continual_learning && PYTHONPATH=src taskset -c <lane> /workspace/venvs/clr/bin/python -m pytest -q -p no:cacheprovider tests`.
CPU lane: 48-55, 96-103 only (Crucible 6 WORKSTREAMS_R.md reserves these for CLR; it owns 24-47, 80-95, 104-111). Never CPUs 0-23/56-79, never GPUs.
