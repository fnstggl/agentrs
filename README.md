# CAM Live — learning-state backup (branch `backup/cam-live`)

This branch holds CAM Live's accumulated learning state and the records of its live runs. It is separate from the
implementation code on branch `feat/cam-live` and shares no history with it (orphan branch). Large binaries are in
Git LFS (`*.pt`, `*.safetensors`).

Made on 2026-11-29 on the operator's instruction (`cam_live/docs/amendments/2026-11-29_backup_and_zero_intervention.md`
on `feat/cam-live`). The source machine had no persistent volume.

## Contents

| Path | What | Size |
|---|---|---|
| `runs/discord-100-planning-20261128T223555Z/checkpoints/ckpt_00000093/` | live attempt 4's newest committed learner checkpoint: trainable weights of every group (`weights/*.safetensors`: experiential, semantic adapters, heads, reward, buffers), **optimizer states** (`optim/`), auxiliary learner state (`aux.pt`: meta-learner batches, predictor, goal-free state, RNG states, persistent state), fast Bayesian state, lifetime context, RNG, `state.json`, `MANIFEST.json` with per-file sha256 | 1.45 GB |
| `runs/discord-100-planning-20261128T223555Z/learner/promoted/` | the learner's promoted (validated) snapshot and promotion log, used for rollback | 0.8 GB (shares LFS objects with the checkpoint where identical) |
| `runs/<each of attempts 1-4>/learner/` | experience store (`experience.sqlite` + `experience.sqlite.blobs/`), prediction registry, experiment registry, outcome ledger, credit selection, learner updates | 3-40 MB each |
| `runs/<each attempt>/*.jsonl, journal.md, state.json` | the run's decision, event, prediction, learning-update, meta-update, obstacle, operator-report, experiment, verifier and authorization-audit records; runtime state | 9-32 MB each |
| `runs/<each attempt>/task.yaml, task.json, run.json, preflight.json, control.json, control.pub` | the task CAM received (objective verbatim), the run's configuration and preflight | small |
| `runs/<run>.signed.json` | the signed live authorization record of each attempt (public signature; no key) | small |
| `MANIFEST.sha256` | sha256 of every data file (all files except `README.md`, `RESTORE.md`, `.gitattributes`, `VERIFIED.txt` and itself) | |

The four runs: attempt 1 `…T083454Z` (code d1d06dc), attempt 2 `…T104208Z` (a0f3411), attempt 3 `…T144554Z`
(6cba496), attempt 4 `…T223555Z` (7b9f026). Only attempt 4's weights are included: it is the newest learning state,
and the earlier attempts' learners were separate lineages on older code (no warm start between attempts); their
experience stores and records are included.

### Added 2026-11-29 ~17:40 UTC: live attempt 5 (CAM on Ornith-1.5-9B)

| Path | What | Size |
|---|---|---|
| `runs/discord-100-planning-20261129T131315Z/checkpoints/ckpt_00000064/` | live attempt 5's final learner checkpoint, written by `cam-live stop` at 17:11 UTC. It holds the weights of every trainable group on the Ornith-1.5-9B backbone (81,182,455 trainable parameters, including LoRA on 8 attention and 24 DeltaNet layers), optimizer states, auxiliary state, fast state, lifetime context and RNG. This is CAM's newest lifetime state. | 1.3 GB |
| `runs/discord-100-planning-20261129T131315Z/learner/` | experience store, prediction registry, outcome ledger and head, credit selection, learner updates, `init_from.json` (warm-start provenance) | 28 MB |
| `runs/discord-100-planning-20261129T131315Z/init/source.json`, `init/store/` | the warm-start source this run started from (EU's `ckpt_orn_cq1o`, lifetime mode) and the 28 retention-replay records copied with it | 2 MB |
| `runs/discord-100-planning-20261129T131315Z/*.jsonl` etc. | the run's records, as for attempts 1-4 | 21 MB |

Attempt 5 ran code `1645b75` on `feat/cam-live` with `configs/ornith_live.yaml`. Its lineage:
EU's Ornith workshop training (`ckpt_orn_cq1o`, not included: the lifetime state it carried is inside
`ckpt_00000064`) → attempt 5. Its warm-start copy of the source checkpoint (`init/checkpoint`, 0.95 GB) is
left out for the same reason.

The backbone is reproducible: `ornith-ai/Ornith-1.5-9B` at revision `489cb97981b8654bcfcf30ce1f94ed1b62e07b53`.

The sanitization checks below were rerun on the added tree with the same results:
- no real credential, credential pattern or operator e-mail, including inside compressed files;
- no `username` / `global_name` / `email` / `avatar` / `phone` fields;
- the only real Discord IDs are the guild, the bot application, and the server's own channels and roles, all created
  27-29 Nov by the bot. The few older ID-shaped numbers are digit runs inside hashes and nonces.

## Not included, and why

* **Secrets and keys** (never in this repository): run vaults (`vault/`), the authorization service's keys and state
  (`auth/keys`, `auth/state.sqlite`, `auth/policy.yaml`), the verifier's secrets and key, the executor grant key, the
  learner runtime key (`learner/runtime.key`), the operator control key (`operator/control.key`), the log redaction salt
  (`.redaction_salt`, which would let member pseudonyms be linked back to accounts), browser profiles.
* **Participant data**: none beyond pseudonyms. Member identifiers in the records are HMAC pseudonyms
  (`member:<16 hex>`); the salt is not included. The server had no members other than its owner and the bot. Scanned
  before upload (see below).
* **Reproducible artifacts**: the code (branch `feat/cam-live`; each run's code snapshot equals the named commit), the
  pretrained backbone (`Qwen/Qwen3-4B` at revision `1cfa9a7208912126459214e8b04321603b3df60c`, downloadable from
  Hugging Face), older checkpoints of attempt 4 (ckpt_00000092 and before), earlier attempts' weights, evaluation and
  staging runs (their results are committed under `cam_live/docs/evidence/` on `feat/cam-live`).
* The executor's sandbox and browser workspaces (blank tabs only).

## Sanitization checks run before upload

On the staged tree, including inside compressed files (`cam_live/tools/secret_scan.py`'s expansions):
* every real credential value of this machine (4 values, exact match, never printed): 0 files;
* the credential patterns of `tools/secret_scan.py`: 0 files;
* the operator's e-mail address (exact, case-insensitive): 0 files;
* Discord snowflakes: the only real ones are the server (guild), the bot application and the server's own channels;
  the other ID-shaped numbers are digest fragments, counters or placeholder IDs the model wrote into its arguments
  (none occurs in a user-identifying field); no `username` / `global_name` / `email` / `avatar` fields.

Restoration: see `RESTORE.md`.
