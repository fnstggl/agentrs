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

### Added 2026-11-29 ~19:00 UTC: the workstreams' learning state and experiment records (`experiments/`)

Operator instruction of amendment 2026-11-29d ("back up its final learning state and all remaining important
non-reproducible experimental artifacts"). `experiments/cam_live/<area>/` mirrors `runs/cam_live/<area>/` of the source
machine; `experiments/scratchpad/<workstream>/` mirrors the coordinator session's scratchpad (cleared on reboot). What is
left out, and why, is listed in `UNBACKED.md`.

**Learned weights, optimizer states and learner stores**

| Path (under `experiments/`) | What | New LFS |
|---|---|---|
| `cam_live/eu/ornith/attempt5/OC_cq_v2/` | EU's Ornith-experienced checkpoint **v2o** `checkpoints/ckpt_orn_cq2o` (the next warm-start candidate after attempt 5's v1o; also trained on OBp): OC's experiential core, buffers and optimizer states + the consequence head trained by replay on every store in Ornith embeddings; `learner/` = OC's final learner directory, so the lifetime retention records resolve. A warm-start run layout (EU.md, "Ornith-experienced checkpoint for live attempt 5"). | 0.98 GB |
| `cam_live/eu/ornith/attempt5/OC_cq/` | **v1o** `checkpoints/ckpt_orn_cq1o`, live attempt 5's warm-start source, same layout | 0.03 GB (shares the rest with v2o) |
| `cam_live/eu/experienced/ckpt_00000095`, `ckpt_00000096` | Qwen3-4B experienced checkpoints: attempt 4's `ckpt_00000093` + the consequence head trained on 20 stores (95, Discord-experienced, used by LA's Cxr) and + 6 workshop runs (96, workshop-experienced, used by LA's Cwr / Cwr2 / Cwh) | 0.06 GB (shares the rest with `ckpt_00000093`) |
| `cam_live/cb/bb/OBp_s0/agent/` | CAM on Ornith-1.5-9B, `backbone_prior` arm of the paired OBp / OC run (CB.md §10.10): final learner checkpoint after 5 objectives (`checkpoints/final`) and its learner stores | 0.98 GB |
| `cam_live/ll/` | LL's complete runs: CPU arms A-E / Ef / Cnl, CPU and full transfer, full-size warm starts (weights, lifetime, superset) with their checkpoints and stores | 0.02 GB |
| `scratchpad/LA/runs10/Cwh_s0/agent/learner/promoted/ckpt_000007_80e34d06` (added ~19:20 UTC) | LA's arm **Cwh** (world 0, seed 0, 6 objectives x 15 decisions, `calibrated_residual` with interactions): warm-started from EU's workshop-experienced `ckpt_00000096` in weights mode with fresh semantic adapters; its final promoted learner snapshot (weights, optimizer states, aux), the arm's learner stores beside it in `agent/learner/`, its records in `runs10/Cwh_s0/obj*` and `runs10/Cwh_s0.json`. LA's strongest arm of the world-0 block. | 0.72 GB |

**Experiment records** (decisions, predictions, events, learning / meta updates, experience stores, results JSON, logs;
no checkpoints unless listed above). Thirteen experience stores of runs that were stopped early (e.g. `cb/bb/NBN_s0`,
`cb/bb/RF4N_s0`, LA's `runs7/Cr2na_s1`, `runs6_old`) had rows only in their SQLite write-ahead log; the copies here
have the log checkpointed into the file (made on a copy; corrected at ~19:20 UTC, the 18:52 commit lacked those rows)

| Path (under `experiments/`) | What |
|---|---|
| `cam_live/eu/` | EU: datasets (`data`, `ds`, `ds_la`, `ornith/ds_orn`), held-out / replay / rotation / interference / guard results (`out`, `interf*`, `guard*` incl. `guard_la`, the slow-guard scores, reports and scan for LA, refreshed ~21:40 UTC, `ws`, `ornith/*.json`), OC / OBp store snapshots (`ornith/snap`) |
| `cam_live/cb/` | every CB run (`bb`, `bbcpu`, `cpu2-4`, `ev`, `gpu`, `pl`, `think`): per-objective records and the agents' learner stores, incl. OC_s0 / OBp_s0 / OCT_s0 on Ornith and the Qwen3-4B B' pairs |
| `cam_live/st/`, `cam_live/ct/`, `cam_live/rehearsal_sep/`, `cam_live/research/`, `cam_live/discord_check_20261127T055254Z/` | ST's, CT's, the separation rehearsal's and the first Discord check's records |
| `cam_live/eval/` | the evaluation suites v2-v6: results and per-arm records (OE, PS paired), without code snapshots and checkpoints |
| `scratchpad/LA/` | LA's workshop runs `runs1`-`runs10` (records, per-arm results JSON, pair checks), chain scripts and logs, smoke results; `snap9`, `snap10`, `snap10b`, `snap11` (added ~21:40 UTC on LA's list: the code snapshots its arms ran, snap9 / snap10 with working-tree files that are not in git) |
| `scratchpad/{AU,CT,CB,eu,ll}/` | the other workstreams' scratch results and logs (AU's zero-intervention demo records, CT's stores and replay results, CB's diagnostics) |
| `scratchpad/{G4,G_pr,g_rt,work,realwork,realwork2,briefs,_files}/` (added ~19:20 UTC) | the coordinator's earlier probes and diagnostics (G4 / G_pr gate checks, runtime probes, real-model smoke stores), the workstream briefs, and the scratchpad's loose result files (`_files`: its top-level JSON / logs / scripts) |
| `IN_EVIDENCE.txt` | 208 result files of these trees (7.7 MB) that are byte-identical to files committed under `cam_live/docs/evidence/` on `feat/cam-live` (checked against the pushed branch): left out here, listed with their sha256 and the evidence path to copy back |

### Added 2026-11-29 ~21:00 UTC: live attempt 6 (CAM on Ornith-1.5-9B, warm start from attempt 5)

| Path | What | Size |
|---|---|---|
| `runs/discord-100-planning-20261129T171241Z/checkpoints/ckpt_00000061/` | live attempt 6's final learner checkpoint (model version m46.3, 53 decisions), written at 20:20 UTC when the task's compute budget was exhausted (compute_s 7200); the run was then stopped (20:51). Weights of every trainable group on the Ornith-1.5-9B backbone, optimizer states, auxiliary state, fast state, lifetime context and RNG. Attempt 6 was warm-started in lifetime mode from attempt 5's `ckpt_00000064`, so this is CAM's newest lifetime state in this backup (live attempt 7 continues from it). | 1.3 GB |
| `runs/discord-100-planning-20261129T171241Z/learner/` | experience store, prediction registry, outcome ledger and head, credit selection, learner updates, `init_from.json` | 26 MB |
| `runs/discord-100-planning-20261129T171241Z/init/source.json`, `init/store/` | the warm-start source (attempt 5's `ckpt_00000064`, lifetime mode, identity sha256 `05e055a6...`) and the 28 retention-replay records copied with it | 2 MB |
| `runs/discord-100-planning-20261129T171241Z/*.jsonl` etc., `runs/discord-100-planning-20261129T171241Z.signed.json` | the run's records and signed authorization record, the same file set as attempt 5 | 30 MB |

One edit in this copy: `exec/events.jsonl` held a third-party web app's public client SDK key in 4 request URLs
(a feature-flag fetch of a site CAM browsed), which GitHub's push protection rejects; the copy has it replaced by
`[REDACTED:third-party-client-key]` (the source file on the machine is unchanged, so that file's checksum differs from
the original's).

Attempt 6 ran code `2865f19` on `feat/cam-live` with `configs/ornith_live6.yaml`. Left out as for attempt 5: its
superseded `ckpt_00000060`, its warm-start copy `init/checkpoint` (= attempt 5's `ckpt_00000064`, in this backup), keys,
salts, vault, browser profile and sandbox. Lineage: OC (CB) -> EU's v1o `ckpt_orn_cq1o` -> attempt 5 `ckpt_00000064`
-> attempt 6 `ckpt_00000061` -> attempt 7.

### Added 2026-11-29 ~21:45 UTC: live attempt 7, first run (records and stores only)

`runs/discord-100-planning-20261129T205254Z/` (+ `.signed.json`): warm-started from attempt 6's `ckpt_00000061`, it
made 1 decision and was stopped at 21:38 UTC at a checkpoint (`ckpt_00000002`) under operator directive 2026-11-29e,
so that CAM's lifetime continues on the adaptive task in a relaunched run (`discord-100-planning-20261129T213850Z`,
added when it ends). Its records, learner stores, `init/source.json` and `init/store` are here; its checkpoint is not
(superseded by the relaunched run's final checkpoint; `UNBACKED.md`). 4.4 MB, no LFS.

### Added 2026-11-29 ~22:15 UTC: LC's learning-cycle weights and records, XA's records (`experiments/cam_live/{lc,xa}`, `experiments/scratchpad/lc`)

| Path (under `experiments/cam_live/lc/`) | What | New LFS |
|---|---|---|
| `v2/p1/L/w0`, `v2/p1/L/w1`, `v2/p1/L/w2` `/weights_final.pt` | LC's full mechanism L (n-step goal-conditioned value, hindsight goals, latent transition + VICReg, core and heads trained) after its 8-objective ServiceLab lifetime in worlds 0-2, version 2 of the main runs: the transfer sources | 0.70 GB |
| `main_gpu/p1/L/w0`, `main_gpu/p1/L/w1` `/weights_final.pt` | the same arm in the first main runs (GPU), worlds 0-1 | 0.46 GB |
| `v2/p3/E/w0/weights_final.pt` | transfer arm E (trained network + trained heads, in-run learning) on world 0's held-out features | 0.23 GB |
| `emb/emb_cache.pt`, `emb2/emb_cache.pt`, `emb*/prior.json` | Ornith-1.5-9B embeddings of every ServiceLab text and Ornith's prior over each objective's action set (the one GPU job, `scripts/lc_embed.py`); with the code they reproduce every LC run | 0.03 GB |
| everything else under `lc/` | every arm's and world's `decisions.jsonl`, `summary.json`, `run.log`, the job lists, batch / chain logs, reports and probes (`cmp/` holds relative links to the compared runs) | (git) |

The selection is LC's own keep-list, in its priority order (`lc/KEEP.txt`). Records refreshed at 00:45 UTC
(LC final as of 00:42, its commit 0f6cb56f): `v2`-`v6`, `v2long` (16 objectives per lifetime) and `v2xl` (final at 01:26, 8 of 8 worlds,
pushed ~01:30); the optional v6 weights file (`v6/p1/L/w0`) is not included (budget: the relaunched live run first). `experiments/cam_live/xa/`: XA's datasets and records (`data`,
`ds`, `ws_ornith/XAo_s0` records and `XAo_s0.json`, logs). Its checkpoints are not included (`UNBACKED.md`); its findings are
in `docs/XA.md` and `docs/evidence` on `feat/cam-live`. `experiments/scratchpad/lc/`: LC's scratch records (smoke and
pre-flight runs) without their weights. Load an LC weights file with LC's harness (`scripts/lc_cycle.py`, `docs/LC.md`
§3: the transfer arms load a world's final L weights).

### Added 2026-11-30 ~02:15 UTC: live attempt 7, relaunched run (CAM's newest lifetime state)

| Path | What | Size |
|---|---|---|
| `runs/discord-100-planning-20261129T213850Z/checkpoints/ckpt_00000095/` | the relaunched run's final learner checkpoint (model version m73.6, 88 decisions), written at its window-end checkpoint at 02:05 UTC (adaptive task of operator directive 2026-11-29e; status: window-end checkpoint reached (02:05); M closes the run for the final backup before the rental ends). Weights of every trainable group on Ornith-1.5-9B, optimizer states, auxiliary state, fast state, lifetime context and RNG. **CAM's newest lifetime state**: OC -> v1o -> attempt 5 `ckpt_00000064` -> attempt 6 `ckpt_00000061` -> attempt 7's first run `ckpt_00000002` -> this. | 1.55 GB |
| `runs/discord-100-planning-20261129T213850Z/learner/`, `init/source.json`, `init/store/` | experience store and registries; the warm-start source (`ckpt_00000002` of `discord-100-planning-20261129T205254Z`, lifetime mode) and its retention records | 30 MB |
| `runs/discord-100-planning-20261129T213850Z/*.jsonl` etc., `.signed.json` | the run's records and signed authorization record, the same file set as attempts 5 and 6 | 55 MB |

The run used code `692db1a` on `feat/cam-live` (`code_692db1a`). Left out as for attempts 5-6: superseded checkpoints, the
warm-start copy `init/checkpoint` (= the first run's `ckpt_00000002`, superseded), keys, salts, vault, browser profile,
sandbox.

## Not included, and why

The complete list, with paths, sizes and how to regenerate each item, is `UNBACKED.md`. In short:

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

**Added for `experiments/` (2026-11-29 ~19:00 UTC).** The same scanner (`scan_backup.py`: real credentials, patterns,
e-mail, inside gzip / xz / bzip2 / zip, so inside every `.pt`) on the staged tree: 0 / 0 / 0 files. The experience
stores' blob files are **zlib** streams, which `secret_scan.py` does not expand, so a supplementary scan expanded zlib
and every BLOB / TEXT value of every SQLite file as well (all files except the tensors): 0 credentials, 0 patterns,
0 e-mail. It was also run on the trees already on this branch (attempts 1-5): 0 / 0 / 0. Its other findings, checked
by hand:
* personal-data fields: 2 hits in records, both text the model wrote (`'username:password'` in a reasoning trace; an
  `example.com` address in generated code); the e-mail fields in AU's probe script are `example.org` / `.example`
  test addresses. No member names, avatars or phone numbers.
* Discord IDs: the guild, the bot application and IDs created after the guild (2026-11-27T01:13:42Z): its own
  channels, roles and messages (`channel_id`, `role_id`, `message_id`, `id` in the guild's channel list). Every older
  ID-shaped number is a placeholder (`123456789012345678`, `1000000000000000002` of the staging server, `9876...`),
  an ID the model invented in its arguments, a truncated guild ID, or a digit run without an ID context.
* the experimental server's public invite codes appear in run records here and in attempts 2, 3 and 5; they are
  included deliberately (not secrets: the server is meant to be joinable).
* left out at staging: every `vault/`, `auth/`, `verifier/secrets`, `*.key`, `.redaction_salt`, browser profiles,
  sandboxes, sockets, `home/` directories, staging Discord tokens (`*.token`), the first Discord check's member
  snapshot and policy, and code snapshots (see `UNBACKED.md`).

Restoration: see `RESTORE.md`. What is not here: `UNBACKED.md`.
