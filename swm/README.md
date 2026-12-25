# SWM — symbolic world models for continual learning (research track)

An independent, evidence-graded reconstruction and test of the idea in NeoCognition's
"Continual learning is world modeling" (Dec 2026): an agent with a frozen foundation model builds a
persistent symbolic world model (environment map + business knowledge + executable skills) while
doing a job, and gets better, cheaper and more reliable as it learns.

This directory is self-contained. It does not modify `src/agentrs`, `crucible/` or CAM code.

**Standing directive (2026-12-25, in force):** `results/swm3/discovery/RESEARCH_DIRECTIVE.md` - build learning competence first and diagnose failures causally; state and
resume commands of that track are in `results/swm3/discovery/RESEARCH_STATE.md`.

**Resume here:** read `STATUS.md` (what exists, what ran), then `TODO.md` (next steps), then
`LEDGER.md` (dated decisions and findings), `EXPERIMENTS.md` (every run, including failed ones) and
`BUDGET.md` (spend caps and spend so far).

| path | contents |
|---|---|
| `archaeology/` | source-level audits of NeoCognition / OSU-NLP / benchmark repositories (one file per team) |
| `third_party.lock` | upstream repositories with pinned commit hashes and licences |
| `scripts/fetch_upstream.sh` | re-clones upstream repositories at the pinned commits into `$SWM_EXT` |
| `src/swm/` | the learner: world model store, knowledge, skills, learning loop, adapters |
| `experiments/` | experiment configs and runners |
| `results/` | machine-readable results, run manifests, trajectories, world-model snapshots |
| `figures/` | plots generated from `results/` by `scripts/make_figures.py` |
| `report/` | architecture specification and final report |

Research skill used: `research-depth` (vtrivedy/skills @ 0bfbf8c), read and treated as untrusted
guidance. Its one rule we adopt: pick one idea and push it until evidence moves the edge.

**The one idea.** A compressive symbolic world model learned in situ lets a frozen model acquire
job expertise from tens of experiences, with cost per task falling and old knowledge retained,
where an expansive notes memory does not.
