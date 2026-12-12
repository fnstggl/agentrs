# PREREG — thick skills on ServeLearnBench (run id prefix `p3x_slb_thick_`)

Written before the measured run. Worktree `agentrs-swm3/swm` at HEAD 9f333c81c plus the uncommitted thick-skills
changes (files listed in the report); the code is not edited between this file and the end of the measured run.

## Question

Do learned skills do real work: on frozen test tasks, do the agent's OWN environment actions fall when the skills
learned during serving are available, against the same learned system with the skills component fully off?

## Setting (fixed)

- Scenario `banking_l1`, window 0: 84 serving tasks (learning on, one task at a time, update after every task), then
  the 41 frozen test tasks of window 0, each on a private copy of the window snapshot (learning off, no feedback).
- Model `ds-flash`, thinking off, 4096 output tokens per call; nsbox sandbox for every skill run (Linux VM).
- Arms, both tested on the SAME snapshot (the one arm S's learning run writes):
  - **S** = `R2+skills_auto=true+skills_thick=true` (three-component SWM; skills learned automatically: deterministic
    gather / act compilation, sub-family units; thick skill surface: one tool per unit, at most 4 tools, at most
    1,500 tokens of descriptions + schemas + task-start text).
  - **N** = `R2+skills_auto=true+skills_thick=true+snapshot=S+skills=none` (the skills component is not loaded: no
    skill tool, no task-start skill text, and admitted-skill entries of the repository are not served as knowledge).
- Launcher: `results/swm3/slb/p3x_slb_thick_dev/run_all.sh <name> 0 0 <learn cap> <test cap>` (learn S, test S and N,
  `analyze`, `skills --block 12`). An episode whose executor call failed is an infrastructure failure: the learning
  run stops and is resumed at that task; a test row with status `error` is re-run. Nothing else is re-run.

## Runs

- **Measured run: `p3x_slb_thick_m1`** — ONE run of the frozen configuration, reported whatever it shows.
- **Replicate: `p3x_slb_thick_m2`** — the same configuration, started only if the budget allows (hard cap of the
  whole task: $2.50 including development runs); reported next to m1, never instead of it.

## Metrics

Per test task, from the episode's transitions: *own* actions = environment actions issued by the executor itself;
*skill* actions = environment actions issued inside a `skill__*` call; *probe* actions = the plugin's read-back and
precondition reads (counted in neither).

- **Primary**: own environment actions per test task, S − N, paired on the test task, 95% bootstrap CI over tasks
  (`summary.json: paired_diff_use_task_cluster_ci95["N-S:own_actions"]`, sign flipped), and the relative change
  mean(S)/mean(N) − 1 with its bootstrap CI (`paired_rel_own_actions_ci95["S-N:own_actions_rel"]`).
- **Secondary**: share of own+skill actions executed by skills; executor turns; executor prompt tokens per task;
  cost per task; score (x100, S − N paired, bootstrap CI); skill invocations by outcome; measured tokens of the skill
  surface per task; and the serving-stream curve of arm S: own vs skill actions per block of 12 serving tasks.

## Success criterion (all three)

1. own actions per test task reduced by >= 30% (S vs N) with the CI of the paired difference excluding 0;
2. score not lower: lower bound of the 95% CI of S − N (points) > −5;
3. executor prompt tokens per test task not higher in S than in N (mean).

Reported either way, together with: the number and kinds of admitted skills (gather / act / decision; compiled vs
model-written), per-rung outcomes of candidates that failed, the token overhead of the skill surface, and what
still keeps own actions from falling further.

## Development runs before this file was frozen (they count against the cap)

- `p3x_slb_thick_dev/offline_check.py` (no model call): compilation and the ladder on the captured traces of the
  earlier run `p3x_slb_skills_w0c`. Changes after it: a lookup whose argument an earlier read answered is a flow
  read even when the task text also holds the value; a gather skill whose root is a flow read of a bigger one is
  dropped.
- `p3x_slb_thick_d1` (live, 30 serving + first 10 test tasks, both arms). Observed: own actions per test task 1.7 (S)
  vs 6.5 (N); every test task of the slice scored 0 in both arms (the first 16 test tasks of this window score 0
  in every earlier run and arm, so the slice says nothing about score). Change after it: a compiled version that
  has passed the whole ladder supersedes its predecessor also when use evidence had made that one trusted (in d1 a
  thicker gather version was admitted and never took over).
- `p3x_slb_thick_d2` (live, 36 serving + first 10 test tasks, both arms): the check of that change. No code change
  after it (see the amendment line below, added before m1 starts).

## Amendment before m1 (still before the measured run)

- `p3x_slb_thick_d2` finished: own actions per test task 1.0 (S) vs 7.8 (N) on its 10-task slice, all 20 skill
  invocations succeeded; scores 0 in both arms on that slice (as in d1). During d2's learning run two more changes
  were made (neither changes what d2's learning process had loaded): a compiled record is never handed to the model
  for repair; a failed run of a READ-ONLY skill that wrote nothing is an inconclusive L3 item (the third in a row
  quarantines). No code change after this line.
- Frozen code: `git diff HEAD -- src experiments tests` sha256 prefix `1e0147df7bae2c36`; new files (compile.py, the thick
  tests and fixtures, run_all.sh, live.sh) concatenated sha256 prefix `8f3ec9aca60de97a`.
- Tests at the freeze: macOS 1771 passed / 22 skipped (skills, core, slb, runtime loop, control, experience) before
  the two changes above, then the thick-skill file again (25 passed) and a second skills + core pass (running when
  m1 started; its result is in the report); VM `tests/swm2/slb3` 34 passed (nsbox).
- Caps: m1 and m2 each `learn 0.45` + `test 0.12` USD. m1 and m2 are started together (the budget allows both:
  development runs so far cost about $0.25).

## Amendment 2 before m1 (still before the measured run): frozen source tree

While the amendment above was written, `git status` showed that ANOTHER track is editing this worktree at the same
time (uncommitted: `src/swm2/knowledge/hygiene.py`, `knowledge/__init__.py`, `learner/tools.py`, insertions marked
"SWM3 policy learning" in `core/system.py`, and the new `src/swm2/policy/`, `experiments/swm3/policy/`,
`tests/swm2/policy/`). Those changes are not part of this task, and the files may keep changing during a 2-hour run
(the test phase starts a new process). Therefore:

- m1 and m2 run from a FROZEN copy of the sources, `results/swm3/slb/p3x_slb_thick_frozen/swm` = `git archive HEAD`
  (9f333c81c) of `src`, `experiments`, `tests` + ONLY the thick-skills files of this task (`core/system.py` rebuilt
  from HEAD with this task's two marked insertions and nothing else). sha256 prefix over its `*.py` / `*.sh` files
  (sorted `shasum` list): `fdf65337cdb1faa3`. This replaces the two digests of the amendment above. Launcher:
  `results/swm3/slb/p3x_slb_thick_dev/run_frozen.sh` (`live_frozen.sh`), otherwise identical to `run_all.sh`.
- The frozen tree was checked before the start: VM `tests/swm2/slb3` 34 passed (nsbox, imports resolved to the
  frozen tree); the macOS suites on the frozen tree were started and are reported.
- The development runs d1 and d2 ran on the shared worktree and therefore INCLUDED the other track's uncommitted
  change to the L2 learner's write gate (`outcome_gate_for`); m1 and m2 do not. This affects what the knowledge
  repository learns in both arms alike, not the skills code.
- Everything else (arms, slices, metrics, success criterion, caps, m1 = measured, m2 = replicate) is unchanged.
