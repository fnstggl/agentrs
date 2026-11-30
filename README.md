# CAM Reuse — learning-state backups (branch `backup/cam-reuse`)

Index of the durable, off-instance backups of CAM Reuse's acquired learning state and non-reproducible experiment
artifacts. Separate from CAM Live's `backup/cam-live` (no shared history, nothing of CAM Live's is changed).

The artifacts themselves are **GitHub release assets** on fnstggl/agentrs, tagged `ckpt-camreuse-<name>-<UTC stamp>`
(the repository's Git LFS storage is nearly full: 10.40 of 10.74 GB per backup/cam-live). Each release holds a tar.gz
(split into <= 1.9 GB parts) and a `MANIFEST.json` with the sha256 of the archive, of every part and of every file in
the archive, the code commit (`feat/cam-reuse`) and what the archive contains. `index/` here mirrors those manifests
(without the per-file lists).

Restore:

```bash
TAG=ckpt-camreuse-...            # from index/
gh release download $TAG -R fnstggl/agentrs     # or the browser / API (public repository)
cat *.tar.gz.part* > state.tar.gz && sha256sum state.tar.gz   # compare with MANIFEST.json archive_sha256
tar xzf state.tar.gz
```

Code: branch `feat/cam-reuse` (`cam_reuse/CAM_REUSE.md`, `cam_reuse/UPSTREAM.md`, `cam_reuse/RESULTS.md`).
