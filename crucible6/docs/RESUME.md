# Crucible 6 — central resume document (RECOVERY_DIRECTIVE section 24)

A new orchestration session resumes from this file without the previous conversation. Update it at every merge,
launch and milestone. Last update: 2026-12-10 about 08:15Z (D6-115: stopped; final code commit C = 8c0f632d2; registration next).

**STOPPED 2026-12-10 about 08:15Z at the owner's request (D6-115). Start with `docs/PHASE3_HANDOFF.md`: what is
done, what remains in order, and the exact commands. Nothing is running.**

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

No workstream agent is running. Status files: `git show origin/<branch>:crucible6/docs/status/R1_<WS>.json`.

| WS | branch | worktree | lane | state |
|---|---|---|---|---|
| WS-G7 | c6/g7-1 e4e34bbb0 | /workspace/agentrs-wt-c6-g7 | released | Gate 7 pilot COMPLETE (D6-113): no learner above chance in D-F; merges AFTER the Phase 3 registration commit |
| WS-P3B | c6/p3b-1 ae82fbd7b | /workspace/agentrs-wt-c6-p3b | released | Phase 3 build COMPLETE (rounds 1-4), merged at C |
| lead | feat/crucible-6-universe | /workspace/agentrs-wt-c6 | 24-27,80-83 | merges, suites, records; next: Phase 3 registration (section 5) |

Free lanes: 28-29,84-85; 30-31,86-87; 32-33,38-39,88-89,94-95; 34-35,90-91; 36-37,92-93; 40-43,106-108; 44-47,109-111.
Phase 3 needs one lane of at least 14 logical CPUs and about 40 GB RAM (a slot in the entry, chosen at registration).

Done and merged into feat: WS-LI (c6/li-1), WS-PERF (c6/cam-3), WS-CAM (c6/cam-4, adapter 6.0), WS-WM (c6/wm-1),
WS-CL (c6/cl-1), WS-PERSIST (c6/persist-1), WS-OBS (c6/obs-2, c6/obs-3, c6/obs-4 deployed), WS-FAM (c6/fam-2),
WS-SK (c6/sk-1), WS-DIAG (c6/diag-1), WS-DX (c6/dx-2; DISC_D3 v3), WS-STAT rounds 1-6 (c6/stat-1), Phase 2 pilot COMPLETE
(c6/exp-wm + c6/exp-wm-fix; reviewed: c6/rev-1, c6/rev-3), WS-CAMV (c6/camv-1; CAM-ensdis-1 negative), Phase 3 draft
revision 6 (c6/p3-1 ed3f1abb8), Phase 3 build rounds 1-4 (c6/p3b-1 ae82fbd7b), final review and its closure check
(c6/rev-2 445a3d682). Decisions: DECISION_LOG D6-92 .. D6-113.

## 4. Unmerged work

* c6/g7-1 e4e34bbb0 (Gate 7 pilot): merges after the Phase 3 registration commit, so C's pinned trees stay unchanged
  (D6-113 ruling 3).
* origin/recovery/c6-lead-20261208 is preserved as found (section 2); nothing else is unmerged.
* List unmerged branches at any time:
  `for b in g7-1 p3b-1 p3-1 rev-2 stat-1 exp-wm camv-1; do echo "$b $(git rev-list --count origin/feat/crucible-6-universe..origin/c6/$b 2>/dev/null)"; done`

## 5. Experiments

| experiment | state | where | resume |
|---|---|---|---|
| Phase 2 development pilot (random, frozen, recurrent PPO, CAM 5.0, wm_dreamer(+frozen), ppo_icm, cam60; Family A mixed) | COMPLETE and reviewed: 0 verified discoveries, 149 claims all REJECTED; Gate 2 MET (D6-111) | /workspace/crucible6-runs/exp/phase2 | none |
| WS-DX R1/E1 calibrations; E2 (DISC_D3 v3 on Family A v2) | complete | evidence/raw/DX-r1-20261209; /workspace/crucible6-runs/dx | none |
| C6-SCI-3 size validation, rounds 1-6 | complete; closed for the Phase 3 scope (S = 5, 6) | evidence/raw/STAT-C6SCI3-20261209; /workspace/crucible6-runs/stat | none |
| CAM-ensdis-1 pilot | negative; not registered (D6-112) | /workspace/crucible6-runs/camv/pilot | none |
| Gate 7 pilot, Families D-F (development, descriptive; no D-F verifier) | COMPLETE (D6-113): no learner above chance; C6-FAM-1 confirmed for every arm | /workspace/crucible6-runs/g7; docs/GATE7_PILOT.md on c6/g7-1 | none |
| Family A-C calibration; Family A v2; Families D-F | complete (development) | experiments/discovery/families/results/ | none |
| L4-T | PASSED-SCOPED (D6-89) | pre-release c6-l4t-evidence-20261208 | none |
| Lossless evidence archives: acceptance/E12, acceptance/E8, m3-pilots | archived locally (originals removed after verification) and backed up to GitHub pre-releases | evidence/archives/*/ARCHIVE.json (`restore`, `offsite_backup`) | restore commands there |

**Phase 3 (G3-P3-A2-elementary-discovery-v1): registration APPROVED (D6-113); not registered yet, nothing run.**
Follow PHASE3_PREREG_DRAFT.md 6.7, steps 2-4, from C (the commit that records D6-113):
1. O2 equivalence evidence at C, from a clean worktree at C, alone on its lane (about 3 CPU-h). It must report
   complete, all_bit_equivalent and registration_grade; otherwise registration is refused. Command: the header of
   `experiments/discovery/phase3/o2_equivalence.py` (`run`, then `summary`; output
   /workspace/crucible6-runs/p3/o2-evidence/<C>/).
2. `p3_seal.py init-salts`, then `p3_seal.py build-train-pool`, from the C checkout. Only the sealing script touches
   the sealed root; never open, list or print it. Record only the public commitments and hashes.
3. Fill every `[[SLOT` (section 10 of the draft); re-check seeds 50-55 and 60-65 unused; re-validate the entry.
4. Registration commit on top of C: only the registry entry and the O2 evidence (under `crucible6/evidence/raw/`).
   Full secrets scan, push, and only then start primary training (seeds 50-55) from a clean worktree at that commit.
Then merge c6/g7-1. Before any confirmation re-training (seeds 60-65), archive the primary CAM checkpoints and
re-measure disk (draft 4.7).

## 6. Resource allocations

* CPUs 0-23 and 56-79: live CAM (never used). 48-55 and 96-103: the unrelated continual-learning research session
  (never used). Crucible R1 lanes: section 3.
* GPU: none authorised.
* Disk: about 26 GB free on 2026-12-10 (377 GB disk, shared with live CAM); hard reserve 15 GB. About 4 GB more
  comes back once the owner removes /workspace/crucible6-runs/acceptance/E12.release-staging (temporary upload parts;
  the built-in safety check refused the lead's removal) and the empty acceptance/E12 folder. Archives and their
  GitHub pre-releases: evidence/archives/*/ARCHIVE.json. `/workspace` is NOT a persistent volume: everything that
  matters is pushed.
* Observatory: supervisor program `crucible_observatory`, 127.0.0.1:17311, CPUs 104-105, token in
  /workspace/crucible6-runs/obs/state/token (0600), code from the detached checkout /workspace/agentrs-wt-c6-obs-deploy.
  Access: `ssh -p <instance ssh port> -L 8090:127.0.0.1:17311 root@<host>`, then http://localhost:8090/?token=<token>.
  Snapshot: /workspace/crucible6-runs/obs/snapshot/latest.html. After an instance recycle, reinstall
  crucible6/deploy/observatory/* (docs/OBSERVATORY.md).

## 7. Known defects and outstanding reviews

* DEFECTS.md is authoritative. Open and relevant: C6-FAM-1 (death-drop passive route in E-heatmix and F-chain3;
  fix assigned to WS-FAM after the Phase 3 registration); a D-F verifier with a grasp-and-die control (WS-DX, after
  registration) before any VERIFIED D-F claim; C6-TEST-1 (load-sensitive E11 flakes).
* Outstanding independent reviews (WS-REV): the Phase 3 results review once it has run.
* Waiters wait on explicit PIDs (`kill -0 <pid>`) or on files, never on `pgrep -f` patterns that can match their own
  command line (D6-113). Kill only recorded PIDs: this box is shared with other sessions.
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
