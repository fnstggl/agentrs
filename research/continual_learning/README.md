# CAM Continual Learning Research Initiative (CLR)

Branch `research/cam-continual-learning` (worktree `/workspace/agentrs-wt-clr`), forked from `origin/feat/cam-live`
at `c8db8c48a`. Started 2026-12-08. The operator's directive is in `DIRECTIVE.md` (verbatim).

Goal: find the strongest scientifically defensible architecture for cumulative, persistent, *parametric* learning in
CAM: zero (or provably bounded) catastrophic forgetting, persistent plasticity, forward/backward transfer, bounded
growth, survival across process restarts, all shown by independently verifiable experiments.

## Ground rules (binding for every agent)

1. **Isolation.** Nothing here imports from or modifies live CAM (`cam_live/` runtime), `feat/cam-*` branches, the main
   checkout `/workspace/agentrs`, its venvs, runs or checkpoints. Reading them is allowed (copy, never move or edit).
   Research code lives only under `research/continual_learning/`. Python: `/workspace/venvs/clr/bin/python`.
2. **Compute.** CPU only unless the coordinator borrows a GPU. Never use GPUs 0-1 (live CAM) or CPUs 0-23 / 56-79
   (live CAM and their hyperthread siblings). Research lane: `taskset -c 48-55,96-103`, at most 4 threads per
   process (`OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 torch.set_num_threads(4)`). Other CPUs belong to Crucible 6.
3. **Disk is ~13 GB free.** No dataset or repo download above 300 MB; shallow clones (`--depth 1`) into
   `/tmp/claude-0/clr-repos/`, record the commit SHA, delete after reading. Never commit downloaded code or data.
4. **Public repository.** Never write credential names, secret paths, tokens, e-mail addresses or host secrets into any
   file here.
5. **Evidence tags.** Every claim carries one tag: `[PR]` peer-reviewed publication, `[PP]` preprint,
   `[THM-src]` theorem proved in a cited source, `[THM-ours]` derived here (proof in `theory/`), `[EMP-src]` empirical
   claim of a cited source, `[EMP-ours]` result of an experiment executed here (manifest + command + result file),
   `[CODE]` read from code at a given file:line and commit, `[HYP]` hypothesis / not yet tested, `[PLANNED]`.
   Never call a method "zero forgetting" unless the exact conditions are stated.
6. **Citations must be verified.** Every paper in `kb/papers.jsonl` has a source the agent actually fetched (arXiv id,
   DOI, OpenReview/PMLR/proceedings URL). Unverifiable items are marked `"verified": false` and never cited as fact.
7. **Separation of roles.** Teams that build an architecture do not declare it successful; evaluation and adversarial
   review are done by different agents, and major results need an independent rerun.
8. **Commits.** Only the coordinator commits. Agents write files in their own subdirectory.

## Layout

| path | content | owner |
|---|---|---|
| `DIRECTIVE.md` | operator directive, verbatim | coordinator |
| `kb/papers.jsonl` | machine-readable paper index (schema in `kb/SCHEMA.md`) | literature teams |
| `kb/repos.jsonl` | repository index (url, sha, license, deps, reproduction notes) | repository team |
| `kb/claims.md`, `kb/open_questions.md`, `kb/disagreements.md` | shared knowledge base | everyone (append-only) |
| `lit/` | literature review sections | literature teams |
| `audit/` | audit of existing CAM / Superlearner / Crucible learning | audit teams |
| `theory/` | first-principles theory of forgetting, proofs, impossibility results | theory team |
| `proposals/` | independent architecture proposals | architecture teams |
| `src/clr/` | research package: learners, streams, metrics, evaluators | implementation teams |
| `experiments/` | experiment manifests (registered before running) | experimental design |
| `results/` | raw results, tables, curves | runner + independent evaluator |
| `reviews/` | cross-examination and adversarial reviews | review teams |
| `REPORT.md` | final scientific report | coordinator |
