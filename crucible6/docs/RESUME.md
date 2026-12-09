# Crucible 6 — central resume document (RECOVERY_DIRECTIVE section 24)

A new orchestration session resumes from this file without the previous conversation. Update it at every merge,
launch and milestone. Last update: 2026-12-09 about 23:00Z (D6-112; R1 round continuing).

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
| origin/feat/crucible-6-universe | see `git log -1 origin/feat/crucible-6-universe` (D6-102 or later) | every merge is pushed only after a full suite passes |
| origin/recovery/c6-lead-20261208 | 7ac7dc94a | the interrupted lead's unpushed local merges (li-1 564596744, fam-1 0e6f507f1), preserved as found |

## 3. Workstream heads (R1)

Active (status file: `git show origin/<branch>:crucible6/docs/status/R1_<WS>.json`):

| WS | branch | worktree | lane | state |
|---|---|---|---|---|
| WS-P3B | c6/p3b-1 | /workspace/agentrs-wt-c6-p3b | 40-43,106-108 | Phase 3 build COMPLETE (rounds 1-4); round 4 ae82fbd7b (mark-incomplete, confirm-mint gating) merges next |
| WS-G7 | c6/g7-1 | /workspace/agentrs-wt-c6-g7 | 28-29,84-85 | Families D-F pilot queue running unattended (ppo, ppo_icm, wm_dreamer); agent stood down; steps 2-4 in R1_G7.json once the queue ends; found C6-FAM-1 |
| lead | feat/crucible-6-universe | /workspace/agentrs-wt-c6 | 24-27,80-83 | merges, suites, records |

Free lanes: 30-31,86-87; 32-33,38-39,88-89,94-95; 34-35,90-91; 36-37,92-93; 44-47,109-111 (WS-EXP, WS-CAMV, WS-STAT, WS-REV/REV2/REV3, WS-P3 are finished).

Done and merged into feat: WS-LI (c6/li-1), WS-PERF (c6/cam-3), WS-CAM (c6/cam-4, adapter 6.0), WS-WM (c6/wm-1),
WS-CL (c6/cl-1), WS-PERSIST (c6/persist-1), WS-OBS (c6/obs-2, c6/obs-3, c6/obs-4 deployed), WS-FAM (c6/fam-2),
WS-SK (c6/sk-1), WS-DIAG (c6/diag-1), WS-DX (c6/dx-2; DISC_D3 v3), WS-STAT rounds 1-6 (c6/stat-1), Phase 2 pilot COMPLETE
(c6/exp-wm + c6/exp-wm-fix; reviewed: c6/rev-1, c6/rev-3), WS-CAMV (c6/camv-1; CAM-ensdis-1 negative), Phase 3 draft
revision 5 (c6/p3-1), Phase 3 build rounds 1-3 (c6/p3b-1), final review (c6/rev-2). Decisions: DECISION_LOG D6-92 .. D6-112.

## 4. Unmerged work

* Merged in D6-105: c6/obs-4 976ea7005, c6/rev-1 cb9716e43, the C6-TEST-2 guard. The Observatory is redeployed
  from the merged feat (OBSERVATORY.md sections 4 and 9).
* Next merge batch: c6/rev-1 0efb835c6 (round-2 review), c6/stat-1 (closure records + round 3), c6/exp-wm (review fixes +
  cam60), c6/g7-1 (Gate 7 pilot), c6/p3b-1 (Phase 3 build).
* Phase 3 registration prerequisites (PHASE3_PREREG_DRAFT.md section 7/11): cam60 numbers; WS-STAT rounds 2 and 3; the
  Phase 3 build (driver, sealing script, separate-process verification with no-privileged-path and bit-equivalence
  tests, start-moved builder); the disk archive; the WS-REV final review.
* List unmerged R1 work at any time:
  `for b in exp-1 exp-wm dx-2 stat-1 camv-1 rev-1; do echo "$b $(git rev-list --count origin/feat/crucible-6-universe..origin/c6/$b 2>/dev/null)"; done`

## 5. Experiments

| experiment | state | where | resume |
|---|---|---|---|
| Phase 2 development pilot (random, frozen, recurrent PPO, CAM 5.0, wm_dreamer(+frozen), ppo_icm, cam60; Family A mixed) | arms 1-6 complete: 0 verified discoveries, 122/122 REJECTED; cam60 running | /workspace/crucible6-runs/exp/phase2 | R1_EXP.json on c6/exp-wm (launchers skip finished runs and resume unfinished ones) |
| WS-DX R1/E1 verifier calibrations | complete (development) | evidence/raw/DX-r1-20261209; /workspace/crucible6-runs/dx/r1 | none |
| WS-DX E2 (Phase 3 verifier on Family A v2) | running | /workspace/crucible6-runs/dx/e2 | R1_DX.json on c6/dx-2 |
| C6-SCI-3 size validation, round 1 (DISC_D3 v1, Family A v1) | complete; in independent review | evidence/raw/STAT-C6SCI3-20261209; /workspace/crucible6-runs/stat | none |
| C6-SCI-3 round 2 (Phase 3 scope) | bank build | /workspace/crucible6-runs/stat | R1_STAT.json on c6/stat-1 |
| CAM-ensdis-1 pilot | running | /workspace/crucible6-runs/camv/pilot | R1_CAMV.json on c6/camv-1 |
| Family A-C calibration; Family A v2; Families D-F | complete (development) | experiments/discovery/families/results/ | none |
| L4-T | PASSED-SCOPED (D6-89) | pre-release c6-l4t-evidence-20261208 | none |

Phase 3 (confirmatory, Family A v2, sealed worlds, >= 64 worlds, >= 5 seeds) is preregistered only after: cam60's
numbers, WS-DX E2 (DISC_D3 v3 calibrated on A v2), WS-STAT round 2 (size + multiplicity rule) and WS-REV's reviews.

## 6. Resource allocations

* CPUs 0-23 and 56-79: live CAM (never used). 48-55 and 96-103: the unrelated continual-learning research session
  (never used). Crucible R1 lanes: section 3.
* GPU: none authorised.
* Disk: about 28 GB free at D6-109 after the lossless E12 archive (evidence/archives/acceptance-E12/ARCHIVE.json has the restore command) (377 GB disk, shared with live CAM); hard reserve 15 GB; caps per workstream in
  WORKSTREAMS_R.md. `/workspace` is NOT a persistent volume: everything that matters is pushed.
* Observatory: supervisor program `crucible_observatory`, 127.0.0.1:17311, CPUs 104-105, token in
  /workspace/crucible6-runs/obs/state/token (0600), code from the detached checkout /workspace/agentrs-wt-c6-obs-deploy.
  Access: `ssh -p <instance ssh port> -L 8090:127.0.0.1:17311 root@<host>`, then http://localhost:8090/?token=<token>.
  Snapshot: /workspace/crucible6-runs/obs/snapshot/latest.html. After an instance recycle, reinstall
  crucible6/deploy/observatory/* (docs/OBSERVATORY.md).

## 7. Known defects and outstanding reviews

* DEFECTS.md is authoritative. Gating for R1: C6-SCI-3 (layout-level dependence) before any natural-condition claim;
  C6-TEST-1 (load-sensitive E11 flakes).
* Outstanding independent reviews (WS-REV): C6-SCI-3 round 1, then the Phase 2 pilot; every confirmatory
  registration before it runs.
* CPU rule (D6-103/D6-104): taskset wraps every wrapper process (bash launchers, `timeout`, waiters), never only the
  Python process.

## 8. Exact resumption commands

```bash
cd /workspace/agentrs-wt-c6 && git fetch origin --prune && git status -sb
```

```bash
cd /workspace/agentrs-wt-c6/crucible6 && unset XLA_FLAGS; CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 PYTHONPATH=src taskset -c 24-27,80-83 /workspace/venvs/crucible/bin/python -m pytest -q -p no:cacheprovider -n 7 tests
```

```bash
for x in exp-wm:EXP dx-2:DX stat-1:STAT camv-1:CAMV rev-1:REV; do b=${x%%:*}; w=${x##*:}; echo "== $b"; git -C /workspace/agentrs-wt-c6 show origin/c6/$b:crucible6/docs/status/R1_$w.json 2>/dev/null | head -40; done
```

```bash
supervisorctl status crucible_observatory
```

Secrets scan before every push (must print 0; never print the file):
`git diff origin/feat/crucible-6-universe...HEAD | grep -cFf /tmp/claude-0/-workspace/041b8c6f-3695-4bfb-8274-cb7d9bd54777/scratchpad/secnames.txt`.
If that scratch file is gone (scratch directories are not persistent), rebuild it from the lead's private notes
(outside the repository; never commit credential names or paths) before pushing.
