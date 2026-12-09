# Crucible 6 — central resume document (RECOVERY_DIRECTIVE section 24)

A new orchestration session resumes from this file without the previous conversation. Update it at every merge,
launch and milestone. Last update: 2026-12-08 (D6-92, recovery round R1 started).

## 1. Read order

1. This file.
2. `docs/PROGRESS.json` (milestones, acceptance snapshot, next priorities).
3. `docs/WORKSTREAMS_R.md` (current round: lanes, owners, budgets, dependency graph), then `WORKSTREAMS_D.md` section 0.
4. `docs/status/R1_*.json` (one per workstream: branch head, runs, exact next step).
5. The last three entries of `docs/DECISION_LOG.md`.
6. Governing directives: `RECOVERY_DIRECTIVE.md` (priorities), `DISCOVERY_DIRECTIVE.md`, `MASTER_SPEC.md`.

## 2. Integration head

| ref | head | state |
|---|---|---|
| origin/feat/crucible-6-universe | 92ee2c31c (D6-90) | advances to the R1 integration once the full suite passes (D6-92) |
| origin/c6/integ-d692 | see `git log -1 origin/c6/integ-d692` | R1 integration candidate; every R1 workstream branched from it |
| origin/recovery/c6-lead-20261208 | 7ac7dc94a | the interrupted lead's unpushed local merges (li-1 564596744, fam-1 0e6f507f1), preserved as found |

## 3. Workstream heads (R1)

Active (status file: `git show origin/<branch>:crucible6/docs/status/R1_<WS>.json`):

| WS | branch | worktree | lane | state |
|---|---|---|---|---|
| WS-EXP | c6/exp-1 (+ c6/exp-wm for arms 5-6 and CAM 6.0) | /workspace/agentrs-wt-c6-exp(-wm) | 40-47,106-111 and 36-37,92-93 | Phase 2 pilot running (R1_EXP.json) |
| WS-DX | c6/dx-2 | /workspace/agentrs-wt-c6-dx | 30-31,86-87 | power phase + pcal2 running; then protocol 8.7/8.8 |
| WS-FAM | c6/fam-2 | /workspace/agentrs-wt-c6-fam2 | 38-39,94-95 | round 3: Family A v2 |
| WS-SK | c6/sk-1 | /workspace/agentrs-wt-c6-sk | 32-35,88-91 | skill instrument + hierarchical learner |
| WS-DIAG | c6/diag-1 | /workspace/agentrs-wt-c6-diag | 28-29,84-85 | diagnosis of the Phase 2 failure |
| lead | feat/crucible-6-universe | /workspace/agentrs-wt-c6 | 24-27,80-83 | merges, suites, records |

Done and merged into feat: WS-LI (c6/li-1), WS-PERF (c6/cam-3), WS-CAM (c6/cam-4, adapter 6.0), WS-WM (c6/wm-1),
WS-CL (c6/cl-1), WS-PERSIST (c6/persist-1), WS-OBS (c6/obs-2, c6/obs-3). Decisions: DECISION_LOG D6-92 .. D6-98.

## 4. Unmerged and local-only work

* Unvalidated WIP preserved at recovery (NOT in the integration candidate; the owning workstream finishes it):
  c6/li-1 dc1352f55 (evaluator-only event stream), c6/dx-2 2c83b3dd8 (Family A D3 verifier for all types).
* Local-only: none at D6-92 (every local branch with commits beyond its remote was pushed at 21:35Z).
* List unmerged R1 work at any time:
  `for b in exp-1 cam-3 li-1 dx-2 wm-1 fam-2 obs-2; do echo "$b $(git rev-list --count origin/feat/crucible-6-universe..origin/c6/$b 2>/dev/null)"; done`

## 5. Experiments

| experiment | state | where | resume |
|---|---|---|---|
| Phase 2 development pilot (random, frozen, recurrent PPO, CAM-baseline; mixed Family A) | launched by WS-EXP (R1) | /workspace/crucible6-runs/exp/ | docs/status/R1_EXP.json on c6/exp-1 (exact per-run resume commands) |
| Family A-C calibration | complete (development) | experiments/discovery/families/results/ (compact), /workspace/crucible6-runs/fam/calib/ (full) | none needed |
| L4-T | PASSED-SCOPED (D6-89) | pre-release c6-l4t-evidence-20261208 | none |

Nothing was running at recovery time; the previous session's last file write was 14:04Z on 2026-12-08.

## 6. Resource allocations

* CPUs 0-23 and 56-79: live CAM (never used). 48-55 and 96-103: the unrelated continual-learning research session
  (never used). Crucible R1 lanes: section 3.
* GPU: none authorised.
* Disk: about 36 GB free at D6-92 (377 GB disk, shared with live CAM); hard reserve 15 GB; caps per workstream in
  WORKSTREAMS_R.md. `/workspace` is NOT a persistent volume: everything that matters is pushed.
* Observatory: supervisor program `crucible_observatory`, 127.0.0.1:17311, CPUs 104-105, token in
  /workspace/crucible6-runs/obs/state/token (0600), code from the detached checkout /workspace/agentrs-wt-c6-obs-deploy.
  Access: `ssh -p <instance ssh port> -L 8090:127.0.0.1:17311 root@<host>`, then http://localhost:8090/?token=<token>.
  Snapshot: /workspace/crucible6-runs/obs/snapshot/latest.html. After an instance recycle, reinstall
  crucible6/deploy/observatory/* (docs/OBSERVATORY.md).

## 7. Known defects and outstanding reviews

* DEFECTS.md is authoritative. Gating for R1: C6-SCI-3 (layout-level dependence) before any natural-condition claim;
  C6-TEST-1 (load-sensitive E11 flakes).
* Outstanding independent reviews: the Phase 2 pilot result (WS-REV, after WS-EXP reports); every confirmatory
  registration before it runs.

## 8. Exact resumption commands

```bash
cd /workspace/agentrs-wt-c6 && git fetch origin --prune && git status -sb
```

```bash
cd /workspace/agentrs-wt-c6/crucible6 && unset XLA_FLAGS; CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 PYTHONPATH=src taskset -c 24-27,80-83 /workspace/venvs/crucible/bin/python -m pytest -q -p no:cacheprovider -n 7 tests
```

```bash
for b in exp-1 cam-3 li-1 dx-2 wm-1 fam-2 obs-2; do git -C /workspace/agentrs-wt-c6 show origin/c6/$b:crucible6/docs/status/R1_$(echo $b | sed 's/-.*//' | tr a-z A-Z | sed 's/CAM/PERF/').json 2>/dev/null | head -40; done
```

```bash
supervisorctl status crucible_observatory
```

Secrets scan before every push (must print 0; never print the file):
`git diff origin/feat/crucible-6-universe...HEAD | grep -cFf /tmp/claude-0/-workspace/041b8c6f-3695-4bfb-8274-cb7d9bd54777/scratchpad/secnames.txt`.
If that scratch file is gone (scratch directories are not persistent), rebuild it from the file NAMES under
/root/.secrets (one per line, outside the repository) before pushing.
