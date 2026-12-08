# Preamble for every agent in the CLR lab

Root: /workspace/agentrs-wt-clr/research/continual_learning  (git worktree of fnstggl/agentrs, branch
research/cam-continual-learning). Read README.md (binding rules) and DIRECTIVE.md (operator directive) first.

- Write only inside your assigned paths. Do not commit, push, switch branches or touch other worktrees.
- Never modify /workspace/agentrs (main checkout), live CAM runs, its venvs or checkpoints, or any /workspace/agentrs-wt-* other
  than this one. Reading them is allowed. Never use GPUs. Never run anything on CPUs 0-23 or 56-79.
- Heavy commands: `taskset -c 48-55,96-103` with OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 (torch.set_num_threads(4)).
- Python: /workspace/venvs/clr/bin/python (torch 2.14 CPU, numpy, scipy, sklearn, pandas, matplotlib, gymnasium).
  Do not pip-install into it; if you truly need a package, say so in your final message.
- Disk is nearly full (~13 GB free): no download > 300 MB; repos: `git clone --depth 1` into /tmp/claude-0/clr-repos/<name>,
  record `git rev-parse HEAD`, delete when done.
- The repository is PUBLIC: never write credential names, secret paths, tokens or e-mail addresses.
- Tag every claim: [PR] [PP] [THM-src] [THM-ours] [EMP-src] [EMP-ours] [CODE file:line@commit] [HYP] [PLANNED].
- Citations: only cite what you actually fetched and checked (title/authors/year/venue). If you cannot verify a paper
  the directive names, say so explicitly ("could not verify") — never invent ids, venues, numbers or results.
- Append your important claims to kb/claims.md, open questions to kb/open_questions.md, disagreements to
  kb/disagreements.md using the formats in kb/SCHEMA.md (append with `>>`; other agents write there concurrently).
- Final message to the coordinator: <= 500 words: key findings (with tags), what you could not do, files written.
