# Preamble for every session-2 agent in the CLR lab (binding)

Root: `/workspace/agentrs-wt-clr/research/continual_learning` (git worktree of fnstggl/agentrs, branch
`research/cam-continual-learning`). Before anything else read: `README.md` (binding rules), `DIRECTIVE.md` Parts 5-6
(the current operator directive; Parts 1-4 remain binding), `RECOVERY.md`, `STATUS.md`, `kb/SCHEMA.md`.

Rules
- **Write only inside your assigned paths.** Never commit, push, stash, switch branches, or touch any other worktree.
  The coordinator integrates and commits. Never edit another team's proposal or results.
- **Isolation.** Never modify `/workspace/agentrs` (main checkout, live CAM), live CAM runs, venvs, checkpoints, any
  `/workspace/agentrs-wt-*` other than this one, Crucible 6 worktrees or data. Reading is allowed (copy, never move).
  Never kill, pause or renice a process you did not start yourself — not even another CLR team's (verify the pid is
  listed in your own logs, its parent is yours and its affinity is in your lane; see reviews/R5/INCIDENTS.md).
- **Compute.** No GPU. Never run on CPUs 0-23 or 56-79. Run every Python/heavy command under
  `taskset -c <your CPUs>` (given in your brief) with
  `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1` and `torch.set_num_threads(1)`
  (more threads only if your brief says so). Do not start more concurrent processes than CPUs in your lane.
  Python: `/workspace/venvs/clr/bin/python` with `PYTHONPATH=src` (run from the research root). Tests:
  `PYTHONPATH=src taskset -c <cpus> /workspace/venvs/clr/bin/python -m pytest -q -p no:cacheprovider tests`.
  Do not pip-install into the venv; if you truly need a package, say so in your final message.
- **Disk** (~35 GB free, shared): no download > 300 MB; repositories only as `git clone --depth 1` into
  `/tmp/claude-0/clr-repos/<name>` (record `git rev-parse HEAD`, delete when done). Never commit downloaded code/data.
- **Public repository.** Never write credential names, secret paths, tokens, e-mail addresses or host secrets.
- **Evidence tags** on every claim: [PR] [PP] [THM-src] [THM-ours] [EMP-src] [EMP-ours] [CODE file:line@commit] [HYP]
  [PLANNED]. Never write "zero forgetting" without the exact conditions. Distinguish bitwise identity from tolerance
  equality, finite protected samples from task distributions, oracle routing from end-to-end.
- **Citations**: only what you fetched and checked; otherwise write "could not verify". Never invent ids or numbers.
- **Durability.** The session can be interrupted at any time. Write your findings to files in your paths as you go
  (a `PROGRESS.md` in your directory updated at least every major step, with what is done, what is running, and
  what is next). Long experiments: resumable, atomic writes (temp + `os.replace`), completion markers, failure records.
  Background processes you start must write logs to your directory.
- **Experiments** follow `src/clr/evalx/PROTOCOL.md` where applicable: register a manifest before running; report
  per-seed values and 95% intervals; record deviations.
- **KB lines**: put proposed entries for `kb/claims.md`, `kb/open_questions.md`, `kb/disagreements.md` (format
  `kb/SCHEMA.md`, ids `C-<YOURID>-n` / `Q-<YOURID>-n` / `D-<YOURID>-n`) in a `KB_ENTRIES.md` file in your directory;
  the coordinator merges them. Do not append to `kb/*.md` yourself.
- **Final message** to the coordinator (≤ 500 words): key findings with tags, what you could not do, files written.
