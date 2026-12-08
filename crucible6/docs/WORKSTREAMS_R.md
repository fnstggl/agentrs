# Crucible 6 — Recovery round R1 workstreams (D6-92, 2026-12-08)

Governing text: docs/RECOVERY_DIRECTIVE.md (the operator's master recovery, completion and open-ended superlearning
directive of 2026-12-08, verbatim). It sets the recovery sequence and priorities. DISCOVERY_DIRECTIVE.md, MASTER_SPEC.md
and every earlier integrity, isolation and CAM-protection rule stay in force. WORKSTREAMS_D.md section 0 still applies
except where this file overrides it (marked OVERRIDE).

## 0. State at the start of R1

* Gate 0 (recovery) done 21:35Z: every local-only branch and the uncommitted work of the interrupted session pushed
  (c6/cam-2, c6/dx-2, c6/wm-1 new; WIP commits on c6/li-1 dc1352f55 and c6/dx-2 2c83b3dd8, marked NOT validated;
  Family B results + L2 case study on c6/fam-1 a5398de89; the lead's unpushed merges at recovery/c6-lead-20261208).
  Nothing was running at recovery time (last file write 14:04Z).
* Integration candidate (lead, `c6/integ-d692`): feat 92ee2c31c + li-1 564596744 + fam-1 0e6f507f1 (D6-91 local
  merges) + cam-2 59d0b6fa0 + li-1 71b48c8d8 + obs-1 5b9b5de80 + fam-1 a5398de89 + dx-2 152546811 + wm-1 c0138fd20.
  The two WIP commits are NOT in it. feat moves to it after the full suite passes.

## 1. Rules (in addition to WORKSTREAMS_D section 0)

* **Branch** from `origin/c6/integ-d692` (or from your existing workstream branch and merge `origin/c6/integ-d692`
  into it). Work in your own worktree `/workspace/agentrs-wt-c6-<ws>` (create it with `git worktree add` from the
  repository at /workspace/agentrs-wt-c6 if missing). Never commit to feat or to another workstream's branch.
  Never force-push. Never `git stash` (shared stack); use WIP commits.
* **Tests (OVERRIDE).** To avoid redundant full-suite runs, a workstream runs the test modules it owns and the modules
  that import what it changed (`pytest -q -p no:cacheprovider -n <k> tests/test_x.py ...`, `PYTHONPATH=src`,
  `CUDA_VISIBLE_DEVICES=""`, `JAX_PLATFORMS=cpu`, under taskset on its lane). The lead runs the full suite on every
  merge. State in your report exactly which modules you ran.
* **Commit and push at every coherent milestone** (interruption resilience): push the branch, and keep
  `docs/status/R1_<WS>.json` current with {branch, head, done, in_progress, next_exact_step, runs (path, state,
  resume command), disk_used, cpu_h}. A fresh session must be able to resume from that file alone.
* **Secrets scan before every push:** `git diff origin/c6/integ-d692...HEAD | grep -cFf
  /tmp/claude-0/-workspace/041b8c6f-3695-4bfb-8274-cb7d9bd54777/scratchpad/secnames.txt` must print 0 (never print the
  file). Never open /root/.crucible6_sealed. Never record host credential names, paths or contents.
* **CPU.** Run every non-trivial command under `taskset -c <lane>` and bound threads to the lane
  (OMP_NUM_THREADS, MKL_NUM_THREADS, XLA `--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=k`,
  torch.set_num_threads, pytest -n). CPUs 0-23 and 56-79 (live CAM and its hyperthread siblings) are never used.
  48-55 and 96-103 belong to the unrelated continual-learning research session; never use them.
* **GPU.** None. `CUDA_VISIBLE_DEVICES=""`, `JAX_PLATFORMS=cpu`.
* **Disk.** The disk has about 36 GB free and is shared with live CAM. Hard reserve: never let free space fall below
  15 GB (check `df -h /workspace` before any run that writes more than 500 MB). Per-workstream cap under
  `/workspace/crucible6-runs/<ws>/` is in the table. Delete only your own regenerable intermediates, with hashes
  recorded first.
* **Bounded runs only.** Every experiment has a transition budget, a wall limit (`timeout`), checkpoints and an
  atomic state file so it can resume. Launch long runs with `nohup setsid` so they survive the agent; record the exact
  resume command in your status file.
* **Science.** Development data is labelled development. No confirmatory claim without a registered entry. Scripted
  or privileged controllers are feasibility references only. A passing test is software evidence, never evidence of
  intelligence. Unsupported verification modes are UNAVAILABLE, not failures.
* **Learner isolation.** Learner inputs are the v5 observation fields only. No family ids, hidden law parameters,
  recipes, solution trajectories, evaluator criteria or verifier outcomes ever reach a learner.

## 2. Lanes, ownership, budgets

Logical CPU N and N+56 share a physical core.

| WS | branch | lane (logical CPUs) | disk cap | scope this round |
|---|---|---|---|---|
| lead | feat/crucible-6-universe, c6/integ-* | 24-27, 80-83 | - | merges, full suites, registrations, records |
| WS-LI | c6/li-1 | 28-29, 84-85 | 1 GB | finish the evaluator-only event stream (WIP dc1352f55), experiment ids, exact accounting, frozen vs memory-only vs continual distinction, compatibility with every adapter |
| WS-DX | c6/dx-2 | 30-31, 86-87 | 2 GB | finish the Family A D3 verifier for all five types (WIP 2c83b3dd8), verifier power with weak positives and adversarial false positives, D1/D2 wiring for CAM and WM learners |
| WS-PERF (CAM) | c6/cam-3 | 32-35, 88-91 | 2 GB | profile CAM-baseline end to end; numerics-preserving speedups with equivalence tests; variants for anything that is not exact |
| WS-WM | c6/wm-1 | 36-37, 92-93 | 2 GB | validate and finish the recurrent world-model (Dreamer-style) learner and PPO+curiosity so they can join Phase 2 |
| WS-FAM | c6/fam-2 | 38-39, 94-95 | 3 GB | families D (functional artifacts), E (compositional), F (endogenous opportunities): generators + feasibility/learnability calibration |
| WS-EXP | c6/exp-1 | 40-47, 106-111 | 8 GB | Phase 2 development pilot: random, frozen, recurrent PPO, CAM-baseline (+WM when ready) on mixed Family A; learning curves 1e3..1e6; frozen evaluation; D3/D1 scoring; run records to the Observatory |
| WS-OBS | c6/obs-2 | 104-105 | 1 GB | deploy the read-only Observatory as a supervisor service on 127.0.0.1 (no free external port exists), automatic regeneration from real Phase 2 records, replay links |

Later in R1, as dependencies land: WS-CL, WS-SK, WS-CAUSAL, WS-AFF, WS-PERSIST (Mode B universe), WS-CIV, WS-REV
(fresh-context reviews, lane 54-55/110-111 is NOT available this round; reviewers use the lead lane), WS-QA (lead).

## 3. Dependency graph (R1)

```
Gate0 (done) -> integ-d692 + suite -> feat
WS-LI (event stream) ----------------\
WS-DX (Family A D3 all types) --------+--> WS-EXP Phase 2 scoring (D3/D1) --> WS-OBS figures/replays --> Gate 2
WS-PERF (CAM speed) --> WS-EXP CAM budget extension (3e6+)
WS-WM (validated) ----> WS-EXP 5th arm
WS-FAM D-F -----------> Gate 7 (later: WS-AFF, WS-PERSIST)
Phase 2 numbers ------> CAM-improved-* registrations (D6-90 ruling 3), WS-CL/WS-SK/WS-CAUSAL
```

## 4. Reports

Finish with: branch head, files changed, tests run (modules and counts), CPU-h, disk used, open issues, and exactly
what was verified versus assumed. A workstream report is not evidence until the lead or an independent reviewer has
checked it.
