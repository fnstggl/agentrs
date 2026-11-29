# G4 milestone verification — common brief (all four lenses)

You are an independent verifier of CAM Live. You did not write the code you check. Try to **refute** each claim, and issue a
verdict only from what you inspected and executed yourself.

## What is frozen
* Milestone commit: `2f55078` (branch HEAD in the worktree `/workspace/camlive/cam_live`).
* An exact copy of it, extracted with `git archive`: `/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/M/milestone_2f55078/cam_live`.
  **Run code and tests from a copy, never from the worktree.** Make your own `git archive 2f55078 cam_live | tar -x -C <your dir>` under
  `/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/G4/<lens>/`, because other agents keep committing docs to the worktree.
  Command pattern: `cd <copy> && CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock HF_HUB_OFFLINE=1 HF_HOME=/workspace/.hf_home PYTHONPATH=<copy>/cam_live/src /workspace/camlive/.venv/bin/python -m pytest cam_live/tests/<path> -q --rootdir=cam_live -p no:cacheprovider --junitxml=<file>`.
* The whole default suite and the marked suite (`-m "gpu or slow or browser or privileged"`) on that copy are running now and write to
  `.../scratchpad/M/milestone_2f55078/{default,marked}.log` and `MILESTONE_{suite,marked}_2f55078.xml`. Cite them when they finish, but run the
  tests that matter for your requirements yourself.

## What to read
* The operator specification `docs/CAM_LIVE_SPEC.md` is authoritative.
* The priorities: `docs/amendments/2026-11-28_autonomy_and_core_intelligence.md`, especially item 8 with its four evidence levels: implementation
  correctness, integration into the actual runtime, causal influence on behaviour, measured improvement. Also
  `docs/amendments/2026-11-28b_fundamental_intelligence_and_autonomy.md`, especially §8, the milestone criteria.
* Claims: `docs/status/<workstream>.json` (the `requirements` entries name files, tests, evidence and limitations). Workstream reports:
  `docs/*.md`. Earlier verification: `docs/verification/G*.md`, `verdicts_*.json`, `README.md`. The latest are G3_core.md (@6cba496) and G3_act.md (@e7fc3e2).
  Since then there have been, among others:
  * the CB decision loop, the config default since 7b9f026 (`configs/cam_live.yaml` `agent.selection_rule: backbone_prior`);
  * CB2 flags, off by default;
  * CT-1, PS F1 / F2, and AU round 4 (1270623);
  * round-2 fixes for D-RW1/2, D-IMP1-3, D-CR1/2 and G3A-3/4/5/10/12.
* Completion rules: the header of `docs/COMPLETION.md`, generated at 2f55078. Manifest: `docs/CAM_LIVE_COMPLETION_MANIFEST.json`.
* Live runs are **read only**. Never write into them: `runs/cam_live/live/discord-100-planning-*` (attempts 1-4; attempt 4 = `...20261128T223555Z`,
  code snapshot `runs/cam_live/live/code_7b9f026`), with their evidence in `docs/evidence/live/planning_20261128/`.

## Your scope
Your file in `.../scratchpad/M/g4_<lens>.tsv` lists your requirements: id, workstream, current group, title, and why the checker says it is
not complete. Judge every one. For each, give `verified`, `partial`, `failed` or `unverified` (unverified only if you could not check it,
with the reason). Weigh both the engineering claim and its stated limitations: a requirement whose title asks for a capability the evidence
shows does not work is not `verified` just because tests pass.

## Output (yours only)
* `docs/verification/G4_<lens>.md`: what you inspected and executed, a defect list with file:line, severity and a reproduction command,
  and the four-level table for the capabilities in your scope.
* `docs/verification/verdicts_g4<lens>.json`: `{id: {"status", "by": "G4-<lens>", "commit": "2f55078e060...", "supersedes": [lenses this replaces,
  or "all"], "notes", "evidence": [commands / files]}}`. Use the full sha from `git rev-parse 2f55078`.
* Probes go in `docs/verification/repro/g4<lens>/`.
* Commit only these files: `git add <your files>` then `git commit -m "cam live [G4-<lens>]: ..." -- <your files>`. End the message with the line
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never use `git add -A`, stash, checkout or reset. Do not push.

## Rules
* Never edit source, tests, configs, other workstreams' documents or another lens's files. Report defects instead.
* GPU:
  * Any job that loads the real Qwen3-4B or needs more than 4 GB holds the shared lock: tests marked gpu take it themselves; scripts use
    `cam_live.nn.gpu.gpu_lock` or `flock /workspace/agentrs/runs/cam_unified/gpu_heavy.lock`.
  * Hold it for at most 15 minutes and free memory before releasing.
  * Never wrap pytest in flock.
  * At most 3 GPU jobs per lens. Prefer reading the recorded evidence and recomputing from stores on CPU.
* Never touch `/workspace/agentrs`, except the lock file.
* No network access beyond what tests do offline. Never `-m network`.
* Never print, copy or commit a credential: the vault, `/root/.config/camlive` and run `vault/` directories stay unread.
* Disk: keep your outputs under 5 GB and delete scratch copies at the end.
* Finish by 07:30 UTC. Return at most 30 lines: counts per status, the most severe defects, and anything that blocks a claim in the final report.
