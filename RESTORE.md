# Restoring CAM Live on a new GPU instance

Tested on 2026-11-29 from a fresh clone of this branch (section 5). Live attempt 5 (Ornith-1.5-9B) was added the same day: see section 4b.

## 1. Code and environment

```bash
git clone --branch feat/cam-live https://github.com/fnstggl/agentrs.git camlive     # the implementation
cd camlive
# environment, model download and service users: cam_live/docs/REPRODUCE.md sections 1-2
# (Python packages, Qwen/Qwen3-4B at revision 1cfa9a7208912126459214e8b04321603b3df60c, Chromium, uids
#  camauth / camverify / cambrowser / camsbx / camlearn, the shared GPU lock file, CAM_LIVE_GPU_LOCK)
```

The checkpoint of live attempt 4 was written by commit `7b9f026` and loads with `7b9f026` and later commits of
`feat/cam-live` (checked with `2f55078`: all 477 tensors equal, 74,956,535 trainable parameters).

## 2. Learning state

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --branch backup/cam-live --single-branch https://github.com/fnstggl/agentrs.git cam_live_backup
cd cam_live_backup                              # (without GIT_LFS_SKIP_SMUDGE=1 the clone downloads every LFS object)
git lfs pull                                   # all LFS objects: ~5.4 GB on 2026-11-29 19:00 UTC, more later (README)
# or only what you need, e.g. git lfs pull --include "runs/discord-100-planning-20261129T131315Z/**"
# (then sha256sum -c reports the files not pulled as FAILED: check with grep on the pulled paths)
# files byte-identical to feat/cam-live's docs/evidence are listed in experiments/IN_EVIDENCE.txt
sha256sum -c MANIFEST.sha256 --quiet && echo "backup intact"
```

## 3. Put the runs back

```bash
mkdir -p ../camlive/runs/cam_live/live
cp -a runs/. ../camlive/runs/cam_live/live/
```

The restored run directories have no secrets: no vault, keys, salts or browser profiles. As records they are complete
for `cam-live plan-report --run-dir <run>` and `cam-live report` / `status`, and for replay and analysis of the
experience store.

A restored run can't be resumed as the same run. Attempt 4 was stopped, and `cam-live resume` refuses a stopped
run by design. Its runtime key and authorization state are not in the backup either. CAM's learning continues in
a new run that loads this state (section 4).

## 4. Load CAM's learned state into an agent

The learner checkpoint holds the weights, optimizer states and auxiliary learner state of every trainable group. It
loads into an agent built from the default configuration:

```bash
cd ../camlive
CAM_LIVE_HOME=/tmp/camhome PYTHONPATH=cam_live/src .venv/bin/python - <<'PY'
from cam_live.config import CamLiveConfig
from cam_live.agent import build_agent
from cam_live.credit.checkpoint import verify_checkpoint
# the agent's run directory must hold the run's learner stores (learner/: the outcome ledger, experience store and
# registries): the checkpoint records the ledger head and refuses to load without it
import shutil; R = "runs/cam_live/live/discord-100-planning-20261128T223555Z"; W = "/tmp/camhome/restored_run"
shutil.copytree(R + "/learner", W + "/learner"); shutil.copytree(R + "/checkpoints", W + "/checkpoints")
ck = W + "/checkpoints/ckpt_00000093"
assert not verify_checkpoint(ck), verify_checkpoint(ck)      # manifest and per-file sha256
agent = build_agent(CamLiveConfig.load(), run_dir=W)
agent.load(ck)                                              # weights + optimizers + aux + fast state + RNG
print(agent.restore_report)
PY
```

A full check that compares every saved tensor with the loaded model is the probe
`cam_live/docs/verification/repro/g4ops/p02_checkpoint_load.py` on `feat/cam-live` (commit 30fb19f):

```bash
W=/tmp/camhome/p02_run; mkdir -p $W; R=runs/cam_live/live/discord-100-planning-20261128T223555Z
cp -a $R/learner $R/checkpoints $W/
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 CAM_LIVE_HOME=/tmp/camhome PYTHONPATH=cam_live/src .venv/bin/python \
  cam_live/docs/verification/repro/g4ops/p02_checkpoint_load.py $W/checkpoints/ckpt_00000093 $W p02.json
```

### 4b. Continue CAM's lifetime in a new run (warm start; `feat/cam-live` since the LL workstream)

`cam-live run` now takes `--init-from PATH --init-mode lifetime|weights`. `PATH` is a checkpoint or a restored run
directory; for a run directory, its newest intact checkpoint is used. Lifetime mode carries:
- weights and optimizer states;
- learned calibration;
- retention replay.

The new run keeps its own experience store and records. The source is verified, file by file, and only read: the
run gets a private copy in `<run>/init`.

The newest lifetime state in this backup is the relaunched live attempt 7's final checkpoint
(`discord-100-planning-20261129T213850Z`, `ckpt_00000095`, added 2026-11-30 ~02:15 UTC; restore and start from it like
attempt 6 below, with `--init-from runs/cam_live/live/discord-100-planning-20261129T213850Z`). Before it, it was live attempt 6's final checkpoint (`discord-100-planning-20261129T171241Z`,
`ckpt_00000061`, added ~21:00 UTC), on Ornith-1.5-9B; attempt 6 was warm-started from attempt 5's `ckpt_00000064`, so
it carries attempt 5's lifetime too. (Live attempt 7, warm-started from attempt 6, is added in the final sweep if it
ends before the machine does; README says which run is newest.) It needs the separate Ornith
environment: `.venv_ornith`. On the source machine this was a uv venv (Python 3.12.15) whose `_shared_base.pth` adds the shared base environment's site-packages (on the source machine `/workspace/agentrs/.venv`, the same base `.venv` layers on: torch 2.15.0+cu132, transformers 5.24.0), plus its own `einops==0.8.1`, `fla-core==0.6.0` and `flash-linear-attention==0.6.0`. See `cam_live/docs/REPRODUCE.md` and `docs/CB.md` on `feat/cam-live`. It also needs the backbone at revision
`489cb97981b8654bcfcf30ce1f94ed1b62e07b53`, and the shared Chromium for that interpreter,
`.venv_ornith/bin/python -m cam_live.harness.browser --install-shared`.

```bash
cd ../camlive
R6=runs/cam_live/live/discord-100-planning-20261129T171241Z        # restored in section 3 (newest; R5 = ...T131315Z)
CAM_LIVE_PYTHON=.venv_ornith/bin/python bash cam_live/tools/launch_live.sh --preflight-only \
    --config cam_live/configs/ornith_live6.yaml --init-from $R6 --init-mode lifetime \
    cam_live/tasks/discord_100_planning.yaml                         # checks the source and its backbone signature
# a live run additionally needs the operator's authorization (launch_live.sh without --preflight-only, in a terminal)
```

Checked on the source machine before the upload: `cam-live run --preflight-only ... --init-from <attempt 5 run dir>
--init-mode lifetime` resolved `ckpt_00000064`, verified every file and matched the backbone. Live attempt 6
(`discord-100-planning-20261129T171241Z`) was started from it in this way, and live attempt 7 from attempt 6. The
anonymous-clone check of attempt 6's checkpoint is in `VERIFIED.txt`.

### 4c. The workstreams' checkpoints and records (`experiments/`, added 2026-11-29 ~19:00 UTC)

Put the trees back where the code expects them:

```bash
cp -a experiments/cam_live/. ../camlive/runs/cam_live/          # runs/cam_live/{eu,cb,ll,st,ct,eval,...}
mkdir -p ../camlive/runs/cam_live/scratch && cp -a experiments/scratchpad/. ../camlive/runs/cam_live/scratch/
```

* **Ornith lineage, v2o** (`runs/cam_live/eu/ornith/attempt5/OC_cq_v2`) is a warm-start run layout
  (`checkpoints/LATEST` = `ckpt_orn_cq2o`, `learner/` = OC's learner stores). Start a new run from it like attempt 5
  was started from v1o:
  `cam-live run --config cam_live/configs/ornith_live.yaml --init-from runs/cam_live/eu/ornith/attempt5/OC_cq_v2 --init-mode lifetime ...`
  (Ornith environment as in 4b; `--preflight-only` checks the source and the backbone signature first). v1o
  (`.../OC_cq`) loads the same way. CAM's newest lifetime state is still the newest live attempt's checkpoint (4b).
* **OBp** (CAM on Ornith, `backbone_prior` arm): `--init-from runs/cam_live/cb/bb/OBp_s0/agent/checkpoints/final`
  (the learner stores are in `agent/learner`; CB.md §10.10: the warm start resolves them from `agent/checkpoints/final`).
* **Qwen3-4B experienced heads** `runs/cam_live/eu/experienced/ckpt_0000009{5,6}`: weights mode,
  `--init-from <ckpt> --init-mode weights` with `consequence: {enabled: true}` (EU.md, "Experienced checkpoint for
  LA / LL").
* **LA's workshop arms** (`scratch/LA/...`, Qwen3-4B + 50m core): each `promoted/ckpt_*` is the arm's final promoted
  learner snapshot, with the arm's learner stores beside it in `agent/learner/`; `keep/Cr2_s1_final_ckpt` is Cr2
  seed 1's final checkpoint (its records: `scratch/LA/runs7/Cr2_s1`). Load with `--init-from <ckpt> --init-mode
  weights` (`eval.workshop run ... --init-from`), as LA's Cwr2 / Cwh arms did.
* Every checkpoint directory has a `MANIFEST.json` with per-file sha256: check it with
  `cam_live.credit.checkpoint.verify_checkpoint(<dir>)` (an empty list means intact).

## 5. Verification done when the backup was made

* `git clone --branch backup/cam-live` into an empty directory on the source machine, then `git lfs pull`.
* `sha256sum -c MANIFEST.sha256`: every file matched.
* The checkpoint was verified with `verify_checkpoint`, which checks the manifest and the sha256 of each file.

* The learner checkpoint was loaded from that clone into an agent built from the default configuration (CPU, Qwen3-4B),
  with the run's learner stores copied into the agent's run directory (p02 probe): manifest problems none; every tensor
  equal (experiential 135 / 135, 50,953,773 parameters; semantic adapters 172 / 172; heads, reward and buffers likewise);
  92 decisions and model version m27.3 restored; build 233 s, load 3.9 s. Loading without the learner stores fails
  by design (`IntegrityError: the outcome ledger does not contain the head recorded in the checkpoint`).
  None of the excluded keys (runtime key, salts, vault) is needed to load the learning state.

Details: `VERIFIED.txt`.

## 6. Release-asset backups (from 2026-11-30)

Git LFS on this repository is close to its storage quota, so from 2026-11-30 new learning state is backed up as
GitHub Release assets (no LFS quota; no storage charge on a public repository), made with
`cam_live/tools/release_backup.py` on `feat/cam-live`: each release `ckpt-camlive-<label>` holds a tar split into
parts of at most 1.9 GB, `MANIFEST.json` (sha256 of every part and of every file inside) and `RESTORE.txt`. Vaults,
keys, verifier secrets and browser profiles are excluded and every file is scanned for credentials before upload;
each backup is downloaded again and its sha256 checked.

```bash
git clone --branch feat/cam-live https://github.com/fnstggl/agentrs.git camlive && cd camlive
python3 cam_live/tools/release_backup.py --restore ckpt-camlive-<label> --out restored/     # download, check, unpack
```

* `ckpt-camlive-lcl-sl-w0-learn-20261130` - LCL acceptance experiment (ServiceLab world 0, learning phase): the
  learning arm's final checkpoint (LCL-trained weights, optimizer states, aux state; started from m73.6) and the
  records of the learning arm, its no-update twin and frozen Ornith. Load with
  `agent.init_from(<restored>/sl_w0_learn/learn_L_agent_checkpoint, "weights")` on `feat/cam-live` >= 34a2c05e.
* `ckpt-camlive-live-<run>-<UTC time>` - periodic backups of a live run (`cam_live/tools/backup_loop.sh`): the newest
  learner checkpoint, the learner stores and the run's records; the newest three of each run are kept.

CAM's lifetime state m73.6 (live attempt 7, `ckpt_00000095`) stays in Git LFS on this branch (section 4b); it was
restored on 2026-11-30 on a 4 x RTX 3090 instance: manifest intact, 470 / 470 tensors equal after loading,
lifetime warm start verified (`cam_live/tools/restore_check.py`).
