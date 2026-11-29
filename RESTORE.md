# Restoring CAM Live on a new GPU instance

Tested on 2026-11-29 from a fresh clone of this branch (section 5).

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
git clone --branch backup/cam-live --single-branch https://github.com/fnstggl/agentrs.git cam_live_backup
cd cam_live_backup
git lfs pull                                   # ~2.3 GB of LFS objects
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

**Gap:** `cam-live run` has no option to start a new live run from a checkpoint. There is no warm start of a new run
from a stopped run's learner. Until one exists, a new run starts from fresh initial weights unless it is started
programmatically with an agent that has called `agent.load(ck)` as above.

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
