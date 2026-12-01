# backup/cam-numerical — index of CAM Numerical learning-state backups

Each `index/*.json` describes one GitHub release (`ckpt-camnum-*`) on fnstggl/agentrs holding a tar.gz (split in
1.9 GB parts) of learning state from branch `feat/cam-numerical`: code commit, archived paths (relative to
`$CAM_NUM_HOME`, default `/workspace/cam-num`), archive sha256, parts, and the restore command. Made by
`cam_numerical/scripts/backup_state.py`; results they support: `cam_numerical/RESULTS.md`.

Restore: download the release's parts, `cat <name>.tar.gz.part* > <name>.tar.gz`, check `sha256sum` against
`archive_sha256`, `tar xzf <name>.tar.gz -C $CAM_NUM_HOME`. Upstream data this workstream also needs (Ornith
ServiceLab embeddings + PCA) is CAM Reuse's release `ckpt-camreuse-emb-servicelab-20261130-085145`.
