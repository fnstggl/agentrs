# CAM workstreams — coordination contract (numerical experiential learning <-> strategic policy RL)

Two research workstreams branch from the **same** stable, backed-up CAM Reuse commit
`67563b43e0cb` (`feat/cam-reuse` head, 2026-11-30; learning state indexed on `backup/cam-reuse`):

| workstream | branch | owns | does not build |
|---|---|---|---|
| numerical experiential learning (this branch) | `feat/cam-numerical` | numerical representations, action-conditioned world models, long-horizon values, MuZero-family search, numerical signals into Ornith (value heads, latent conditioning, search-improved targets) | direct policy-gradient / RL training infrastructure for Ornith's acting policy |
| strategic RL of Ornith's acting policy, continual consolidation, persistent cross-environment learning | (the other session's branch) | RL of Ornith's policy weights, consolidation, cross-environment persistence | world models / search |

CAM Reuse (`feat/cam-reuse`) and CAM Live (`feat/cam-live`) are untouched; both workstreams import their code in place.

## 1. Common experience contract

`cam_reuse/src/cam_reuse/experience.py` is the single contract (unchanged here): `Step` (objective text, env id,
observation text, the full candidate set as `Candidate(text, op, args, provenance)` — actions identified by canonical
text, never by position — executed index, `Behaviour` with candidate probabilities **or** generated text + token
log-probabilities, next observation, reward, done / achieved, `source` in {real, observational, imagined}, model
versions), `Feedback` appended later, `ExperienceStore` append-only SQLite (imagined steps refused).

What this workstream adds, without changing the contract (fields go in `Step.predictions` / `Step.extra`):

* `predictions["value"]`, `predictions["q"]` (per candidate, same order as `candidates`), `predictions["model"]`
  (learner id + checkpoint sha) — what a numerical learner predicted *before* the action, so the other workstream can
  use them as critics / baselines and both can audit calibration against the realised return.
* `extra["rep"]` — representation id of any numerical state attached (`pca`, `full`, `parsed`, `ornith_ctx@layer`).
* Search-generated targets (MuZero visit distributions) are **never** written as `real` experience; they are stored
  as `Feedback(kind="search_policy", source="<learner>@<ckpt>")` on the real step they were computed for.

## 2. Model interfaces

* **Numerical critic** (this workstream -> policy RL): `score(step_context, candidates) -> {"v": float, "q": [float]}`
  on the contract's objects; calibrated on real returns (the realised discounted return, gamma 0.9, LC's measure).
  The policy-RL workstream may use it as a baseline / advantage estimator; it is never trusted without a reported
  calibration on held-out worlds.
* **Superior-strategy trajectories** (this workstream -> consolidation / policy RL): trajectories produced by a
  numerical learner or by search, executed in the real environment and verified, stored as `real` steps with
  `behaviour.policy = "<learner>@<ckpt>"`, so either workstream can distil them into Ornith (CAM Reuse's
  consolidation recipe or the RL workstream's trainer) — no separate distillation trainer is built here.
* **Ornith representations** (shared): CAM Live's `embed` (taps 15/23/31, d = 12288) for texts; contextual
  activations of the acting prompt are added here as `rep = "ornith_ctx@<layer>"` with the exact prompt sha256.

## 3. GPU coordination

This instance has **one** RTX 4080 SUPER (32 GB). Rule: before launching a job that needs > 4 GB or > 30 min of
GPU, append a line to `$CAM_NUM_HOME/../GPU_LEASES.log` (`/workspace/GPU_LEASES.log`):
`<utc start> <workstream> <job> <expected GB> <expected minutes> <pid>` and check that the sum of current leases
fits; Ornith-9B inference needs ~19 GB in bf16 and must not be co-scheduled with another Ornith job. The numerical
learners of N1 use ~0.7 GB each. When the policy-RL session runs on another machine, leases are only advisory.

Many small learners share the GPU through **NVIDIA MPS** (`nvidia-cuda-mps-control -d` with
`CUDA_MPS_PIPE_DIRECTORY=/workspace/cam-num/mps/pipe`; `run_isolated.sh` passes it). Without MPS, 8-10 small processes
time-slice and each runs several times slower. A process that does not set the variable runs outside MPS, which
also works. To give a priority job (an Ornith run) the GPU without losing a learner's progress, pause the learner
with `kill -STOP <pid>` (and its children) and resume with `kill -CONT`; note it in the lease log.

## 4. Shared findings

Findings that change the other workstream's decisions are summarised in `cam_numerical/RESULTS.md` (section
"For the other workstreams") and pushed to `feat/cam-numerical`.
