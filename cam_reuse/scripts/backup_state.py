"""Durable off-instance backup of CAM Reuse learning state as GitHub release assets on fnstggl/agentrs.

Why releases: the repository's Git LFS storage is at ~10.4 of 10.74 GB (backup/cam-live's README), so learned
weights cannot go into LFS; release assets have no repository quota (<= 2 GiB per file; larger archives are split).

    python backup_state.py NAME PATH [PATH ...] [--note TEXT]

Creates tag/release ``ckpt-camreuse-<NAME>-<UTC timestamp>`` (target: the current commit of feat/cam-reuse), uploads
a tar.gz of the given paths (split in 1.9 GB parts) and a MANIFEST.json (per-file sha256 inside the archive, part
sha256s, the commit, the paths). Restore: download the parts, ``cat part* > x.tar.gz``, check sha256, extract.
The token is read from $GITHUB_TOKEN or /root/.config/cam_secrets/secrets.env and never written anywhere."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import httpx

REPO = "fnstggl/agentrs"
PART = 1_900_000_000


def token() -> str:
    t = os.environ.get("GITHUB_TOKEN", "")
    if not t:
        p = Path("/root/.config/cam_secrets/secrets.env")
        for ln in p.read_text().splitlines():
            if ln.startswith("GITHUB_TOKEN="):
                t = ln.split("=", 1)[1].strip()
    if not t:
        raise SystemExit("no GITHUB_TOKEN")
    return t


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--note", default="")
    ap.add_argument("--exclude", default="", help="comma list of name patterns to leave out")
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    commit = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    tag = f"ckpt-camreuse-{a.name}-{stamp}"
    excl = [x for x in a.exclude.split(",") if x]
    files = {}
    with tempfile.TemporaryDirectory(dir="/workspace/cam-reuse") as td:
        arc = Path(td) / f"{a.name}.tar.gz"
        with tarfile.open(arc, "w:gz") as tf:
            for p in a.paths:
                p = Path(p)
                for f in ([p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())):
                    if any(e in str(f) for e in excl):
                        continue
                    rel = str(f.relative_to(p.parent))
                    files[rel] = {"sha256": sha256(f), "bytes": f.stat().st_size}
                    tf.add(f, arcname=rel)
        parts = []
        with open(arc, "rb") as src:
            i = 0
            while True:
                b = src.read(PART)
                if not b:
                    break
                pp = Path(td) / f"{a.name}.tar.gz.part{i:02d}"
                pp.write_bytes(b)
                parts.append(pp)
                i += 1
        manifest = {"tag": tag, "commit": commit, "branch": "feat/cam-reuse", "paths": a.paths, "note": a.note,
                    "created_utc": stamp, "archive_sha256": sha256(arc), "archive_bytes": arc.stat().st_size,
                    "parts": [{"name": p.name, "sha256": sha256(p), "bytes": p.stat().st_size} for p in parts],
                    "files": files,
                    "restore": "cat <name>.tar.gz.part* > <name>.tar.gz && sha256sum <name>.tar.gz (= archive_sha256) "
                               "&& tar xzf <name>.tar.gz"}
        mp = Path(td) / "MANIFEST.json"
        mp.write_text(json.dumps(manifest, indent=1))
        h = {"Authorization": f"Bearer {token()}", "Accept": "application/vnd.github+json"}
        with httpx.Client(timeout=600) as c:
            r = c.post(f"https://api.github.com/repos/{REPO}/releases", headers=h, json={
                "tag_name": tag, "target_commitish": commit, "name": tag, "prerelease": True,
                "body": f"CAM Reuse learning state ({a.name}). Code: feat/cam-reuse @ {commit}. {a.note}\n"
                        f"Archive sha256 {manifest['archive_sha256']}; see MANIFEST.json."})
            r.raise_for_status()
            rel = r.json()
            up = rel["upload_url"].split("{")[0]
            for p in parts + [mp]:
                with open(p, "rb") as f:
                    rr = c.post(up, params={"name": p.name}, headers={**h, "Content-Type": "application/octet-stream"},
                                content=f.read())
                rr.raise_for_status()
                print("uploaded", p.name, p.stat().st_size, flush=True)
    out = Path("/workspace/cam-reuse/backups")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}.json").write_text(json.dumps({k: v for k, v in manifest.items() if k != "files"} |
                                                {"n_files": len(files), "url": rel["html_url"]}, indent=1))
    print(json.dumps({"tag": tag, "url": rel["html_url"], "archive_bytes": manifest["archive_bytes"],
                      "n_files": len(files)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
