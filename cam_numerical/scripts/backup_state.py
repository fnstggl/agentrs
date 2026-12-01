"""Durable off-instance backup of CAM Numerical learning state as GitHub release assets on fnstggl/agentrs — the
same mechanism and archive format as CAM Reuse (``cam_reuse/scripts/backup_state.py``: release assets, because the
repository's LFS quota is nearly full; tar.gz split in 1.9 GB parts; MANIFEST.json with per-file sha256), with this
workstream's tag prefix, branch and home. Index entries go to ``$CAM_NUM_HOME/backups`` and are committed to branch
``backup/cam-numerical`` by ``backup_index.sh``.

    python backup_state.py NAME PATH [PATH ...] [--note TEXT] [--exclude pat1,pat2]

The token is read from $GITHUB_TOKEN or $GITHUB_FINE_GRAINED_TOKEN_FOR_AGENTSRS and never written anywhere.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

import httpx

REPO = "fnstggl/agentrs"
PART = 1_900_000_000
HOME = Path(os.environ.get("CAM_NUM_HOME", "/workspace/cam-num"))


def token() -> str:
    t = os.environ.get("GITHUB_TOKEN") or os.environ.get("GITHUB_FINE_GRAINED_TOKEN_FOR_AGENTSRS", "")
    if not t:
        raise SystemExit("no GitHub token in the environment")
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
    ap.add_argument("--exclude", default="", help="comma list of substrings; matching file paths are left out")
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    commit = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    tag = f"ckpt-camnum-{a.name}-{stamp}"
    excl = [x for x in a.exclude.split(",") if x]
    files = {}
    (HOME / "tmp").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HOME / "tmp") as td:
        arc = Path(td) / f"{a.name}.tar.gz"
        with tarfile.open(arc, "w:gz") as tf:
            for p in a.paths:
                p = Path(p)
                for f in ([p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())):
                    if any(e in str(f) for e in excl):
                        continue
                    rel = str(f.relative_to(HOME))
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
        manifest = {"tag": tag, "commit": commit, "branch": "feat/cam-numerical", "paths": a.paths, "note": a.note,
                    "excluded": excl, "created_utc": stamp, "archive_sha256": sha256(arc),
                    "archive_bytes": arc.stat().st_size,
                    "parts": [{"name": p.name, "sha256": sha256(p), "bytes": p.stat().st_size} for p in parts],
                    "files": files,
                    "restore": "cat <name>.tar.gz.part* > <name>.tar.gz && sha256sum <name>.tar.gz (= archive_sha256) "
                               "&& tar xzf <name>.tar.gz -C $CAM_NUM_HOME   (paths are relative to $CAM_NUM_HOME)"}
        mp = Path(td) / "MANIFEST.json"
        mp.write_text(json.dumps(manifest, indent=1))
        h = {"Authorization": f"Bearer {token()}", "Accept": "application/vnd.github+json"}
        with httpx.Client(timeout=1800) as c:
            r = c.post(f"https://api.github.com/repos/{REPO}/releases", headers=h, json={
                "tag_name": tag, "target_commitish": commit, "name": tag, "prerelease": True,
                "body": f"CAM Numerical learning state ({a.name}). Code: feat/cam-numerical @ {commit}. {a.note}\n"
                        f"Archive sha256 {manifest['archive_sha256']}; see MANIFEST.json."})
            r.raise_for_status()
            rel = r.json()
            up = rel["upload_url"].split("{")[0]
            for p in parts + [mp]:
                with open(p, "rb") as f:
                    rr = c.post(up, params={"name": p.name},
                                headers={**h, "Content-Type": "application/octet-stream"}, content=f.read())
                rr.raise_for_status()
                print("uploaded", p.name, p.stat().st_size, flush=True)
    out = HOME / "backups"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}.json").write_text(json.dumps({k: v for k, v in manifest.items() if k != "files"} |
                                                {"n_files": len(files), "url": rel["html_url"]}, indent=1))
    print(json.dumps({"tag": tag, "url": rel["html_url"], "archive_bytes": manifest["archive_bytes"],
                      "n_files": len(files)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
